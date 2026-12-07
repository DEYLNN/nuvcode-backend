//! Per-provider outbound proxy switch.
//!
//! `provider_proxies` stores one row per provider:
//!   mode    = 'off' | 'random' | 'ordered'
//!   proxies = json array of proxy ids, in preference order
//!
//! Semantics (deliberately simple, and safe):
//! - **off**     → no proxy, provider talks upstream directly (default).
//! - **ordered** → try the list top-to-bottom; the first proxy whose request
//!                 does not fail at transport level wins. This is "fallback from
//!                 the first entry" and is what you want when one proxy is flaky.
//! - **random**  → pick a random entry per request, then fall back through the
//!                 remaining ones on transport errors.
//!
//! Rule: when the switch is ON we **never** fall back to a direct connection.
//! Leaking the gateway's own IP is worse than failing the request.
//!
//! Only *transport* failures (connect / timeout / DNS) cause a rotation. HTTP
//! 4xx/5xx are real upstream answers and must reach the caller untouched.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Duration;

use rand::seq::SliceRandom;
use sqlx::PgPool;
use tokio::sync::RwLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyMode {
    Off,
    Random,
    Ordered,
}

impl ProxyMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ProxyMode::Off => "off",
            ProxyMode::Random => "random",
            ProxyMode::Ordered => "ordered",
        }
    }

    pub fn parse(value: &str) -> Self {
        match value {
            "random" => ProxyMode::Random,
            // `custom` = the operator's manual order. Runtime-wise that is the
            // same as `ordered`: walk the saved list top to bottom.
            "ordered" | "custom" => ProxyMode::Ordered,
            _ => ProxyMode::Off,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub proxy_id: String,
    pub url: String,
    pub client: reqwest::Client,
}

pub struct ProxyPool {
    db: PgPool,
    clients: RwLock<HashMap<String, reqwest::Client>>,
}

static POOL: OnceLock<ProxyPool> = OnceLock::new();

/// Called once from `main` after the DB pool exists.
pub fn init(db: PgPool) {
    let _ = POOL.set(ProxyPool {
        db,
        clients: RwLock::new(HashMap::new()),
    });
}

fn pool() -> Option<&'static ProxyPool> {
    POOL.get()
}

/// Ordered candidates for one provider. Empty vec = go direct.
pub async fn plan(provider_id: &str) -> Vec<Candidate> {
    match pool() {
        Some(p) => p.plan(provider_id).await,
        None => Vec::new(),
    }
}

/// Drop cached clients (call after proxy rows or provider settings change).
pub async fn invalidate() {
    if let Some(p) = pool() {
        p.clients.write().await.clear();
    }
}

impl ProxyPool {
    pub async fn settings(&self, provider_id: &str) -> (ProxyMode, Vec<String>) {
        let row = sqlx::query_as::<_, (String, String)>(
            "SELECT mode, proxies FROM provider_proxies WHERE provider_id = $1",
        )
        .bind(provider_id)
        .fetch_optional(&self.db)
        .await
        .ok()
        .flatten();

        match row {
            Some((mode, json)) => (
                ProxyMode::parse(&mode),
                serde_json::from_str::<Vec<String>>(&json).unwrap_or_default(),
            ),
            None => (ProxyMode::Off, Vec::new()),
        }
    }

    /// Raw stored mode string — `custom` and `ordered` share runtime behaviour
    /// but differ in *which* proxies they cover.
    async fn raw_mode(&self, provider_id: &str) -> String {
        sqlx::query_scalar::<_, String>(
            "SELECT mode FROM provider_proxies WHERE provider_id = $1",
        )
        .bind(provider_id)
        .fetch_optional(&self.db)
        .await
        .ok()
        .flatten()
        .unwrap_or_else(|| "off".to_string())
    }

    pub async fn plan(&self, provider_id: &str) -> Vec<Candidate> {
        let (mode, ids) = self.settings(provider_id).await;
        if mode == ProxyMode::Off {
            return Vec::new();
        }
        let raw = self.raw_mode(provider_id).await;

        // `custom` = exactly the operator's hand-picked list.
        // `ordered` / `random` = the whole active pool; new proxies join
        // automatically, nothing to maintain by hand.
        let whole_pool = raw != "custom";

        let rows = if whole_pool {
            sqlx::query_as::<_, (String, String, String, i64, String, String)>(
                "SELECT id, scheme, host, port, username, password FROM proxies \
                 WHERE is_active = true ORDER BY created_at, id",
            )
            .fetch_all(&self.db)
            .await
            .unwrap_or_default()
        } else {
            if ids.is_empty() {
                return Vec::new();
            }
            sqlx::query_as::<_, (String, String, String, i64, String, String)>(
                "SELECT id, scheme, host, port, username, password FROM proxies \
                 WHERE is_active = true AND id = ANY($1)",
            )
            .bind(&ids)
            .fetch_all(&self.db)
            .await
            .unwrap_or_default()
        };

        // Keep the configured order from `proxies`, not the SQL order.
        // `rows` arrives ordered (created_at for the whole pool), so capture
        // that before moving into the map — HashMap iteration is random.
        let db_order: Vec<String> = rows.iter().map(|r| r.0.clone()).collect();
        let mut by_id: HashMap<String, (String, String, String, i64, String, String)> =
            HashMap::new();
        for row in rows {
            by_id.insert(row.0.clone(), row);
        }

        let order: Vec<String> = if whole_pool { db_order } else { ids.clone() };

        let mut candidates = Vec::new();
        for id in &order {
            let Some((id, scheme, host, port, username, password)) = by_id.remove(id) else {
                continue; // proxy was deleted or deactivated
            };
            let url = format!("{scheme}://{host}:{port}");
            let Some(client) = self.client_for(&id, &url, &username, &password).await else {
                continue;
            };
            candidates.push(Candidate {
                proxy_id: id,
                url,
                client,
            });
        }

        if mode == ProxyMode::Random && candidates.len() > 1 {
            candidates.shuffle(&mut rand::thread_rng());
        }
        candidates
    }

    async fn client_for(
        &self,
        proxy_id: &str,
        url: &str,
        username: &str,
        password: &str,
    ) -> Option<reqwest::Client> {
        // Cache key includes the URL + user so editing a proxy row doesn't keep
        // serving a client pointed at the old endpoint.
        let key = format!("{proxy_id}|{url}|{username}");

        if let Some(cached) = self.clients.read().await.get(&key) {
            return Some(cached.clone());
        }

        let mut proxy = match reqwest::Proxy::all(url) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(proxy_id, url, error = %e, "proxy url rejected");
                return None;
            }
        };
        if !username.is_empty() {
            proxy = proxy.basic_auth(username, password);
        }

        let client = match reqwest::Client::builder()
            .proxy(proxy)
            .connect_timeout(Duration::from_secs(20))
            .timeout(Duration::from_secs(300))
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(proxy_id, url, error = %e, "proxy client build failed");
                return None;
            }
        };

        self.clients.write().await.insert(key, client.clone());
        Some(client)
    }
}

/// True when the error means "could not reach the proxy/upstream at all" —
/// the only class of failure worth rotating to another proxy for.
pub fn is_transport(err: &reqwest::Error) -> bool {
    err.is_connect() || err.is_timeout() || err.is_request()
}
