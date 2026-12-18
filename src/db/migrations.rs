use sqlx::PgPool;

pub async fn run(pool: &PgPool) -> anyhow::Result<()> {
    // ── Core tables ──────────────────────────────────────────────

    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS api_keys (
            id TEXT PRIMARY KEY,
            provider_id TEXT NOT NULL,
            key_value TEXT NOT NULL,
            label TEXT,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            rate_limit BIGINT,
            last_used_at TEXT,
            consecutive_use_count BIGINT NOT NULL DEFAULT 0,
            consecutive_error_count BIGINT NOT NULL DEFAULT 0,
            locked_until TEXT,
            last_error_status INTEGER,
            last_error_message TEXT,
            last_error_at TEXT,
            backoff_level BIGINT NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS'),
            updated_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS'),
            key_type TEXT
        )
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE INDEX IF NOT EXISTS idx_api_keys_provider ON api_keys(provider_id, is_active)",
    )
    .execute(pool)
    .await?;

    // Gateway API keys (client-facing auth for /v1/*)
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS gateway_keys (
            id TEXT PRIMARY KEY,
            key_value TEXT NOT NULL UNIQUE,
            label TEXT,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            access_type TEXT NOT NULL DEFAULT 'full',
            allowed_models TEXT NOT NULL DEFAULT '',
            max_tokens BIGINT NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS')
        )
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query("CREATE INDEX IF NOT EXISTS idx_gateway_keys_active ON gateway_keys(is_active)")
        .execute(pool)
        .await?;

    // Blocked models — models admin has disabled per-provider
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS blocked_models (
            id TEXT PRIMARY KEY,
            provider_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS'),
            UNIQUE(provider_id, model_id)
        )
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE INDEX IF NOT EXISTS idx_blocked_models_provider ON blocked_models(provider_id)",
    )
    .execute(pool)
    .await?;

    // Disabled models — global model allowlist (outer middleware)
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS disabled_models (
            model_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS')
        )
        "#,
    )
    .execute(pool)
    .await?;

    // Settings table
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS')
        )
        "#,
    )
    .execute(pool)
    .await?;

    // Default settings
    sqlx::query("INSERT INTO settings (key, value) VALUES ('rtk_enabled', 'true') ON CONFLICT (key) DO NOTHING")
        .execute(pool)
        .await?;
    sqlx::query("INSERT INTO settings (key, value) VALUES ('caveman_enabled', 'false') ON CONFLICT (key) DO NOTHING")
        .execute(pool)
        .await?;

    // Custom OpenAI-compatible providers
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS custom_providers (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            prefix TEXT NOT NULL,
            base_url TEXT NOT NULL,
            validate_url TEXT NOT NULL DEFAULT '',
            color TEXT NOT NULL DEFAULT '#6366F1',
            timeout_secs BIGINT NOT NULL DEFAULT 120,
            first_chunk_timeout_secs BIGINT NOT NULL DEFAULT 200,
            stall_timeout_secs BIGINT NOT NULL DEFAULT 360,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS'),
            updated_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS')
        )
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS custom_provider_models (
            provider_id TEXT NOT NULL REFERENCES custom_providers(id) ON DELETE CASCADE,
            model_id TEXT NOT NULL,
            ctx BIGINT NOT NULL DEFAULT 4096,
            vision BIGINT NOT NULL DEFAULT 0,
            tools BIGINT NOT NULL DEFAULT 1,
            UNIQUE(provider_id, model_id)
        )
        "#,
    )
    .execute(pool)
    .await?;

    // Usage table — per-request token tracking
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS usage (
            id TEXT PRIMARY KEY,
            provider_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            gateway_key_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'success',
            status_code BIGINT DEFAULT 200,
            prompt_tokens BIGINT NOT NULL DEFAULT 0,
            completion_tokens BIGINT NOT NULL DEFAULT 0,
            total_tokens BIGINT NOT NULL DEFAULT 0,
            latency_ms BIGINT NOT NULL DEFAULT 0,
            endpoint TEXT,
            error_message TEXT,
            provider_api_key_id TEXT,
            ttft_ms BIGINT,
            request_body TEXT,
            response_body TEXT,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS')
        )
        "#,
    )
    .execute(pool)
    .await?;

    // Leave historical rows NULL; attribution is recorded only for new requests.
    sqlx::query("ALTER TABLE usage ADD COLUMN IF NOT EXISTS requested_model TEXT")
        .execute(pool)
        .await?;
    sqlx::query("ALTER TABLE usage ADD COLUMN IF NOT EXISTS route TEXT")
        .execute(pool)
        .await?;
    sqlx::query("ALTER TABLE usage ADD COLUMN IF NOT EXISTS workspace TEXT")
        .execute(pool)
        .await?;

    sqlx::query("CREATE INDEX IF NOT EXISTS idx_usage_key ON usage(gateway_key_id)")
        .execute(pool)
        .await?;
    sqlx::query("CREATE INDEX IF NOT EXISTS idx_usage_provider ON usage(provider_id)")
        .execute(pool)
        .await?;
    sqlx::query("CREATE INDEX IF NOT EXISTS idx_usage_model ON usage(model_id)")
        .execute(pool)
        .await?;
    sqlx::query("CREATE INDEX IF NOT EXISTS idx_usage_created ON usage(created_at DESC)")
        .execute(pool)
        .await?;

    // Custom models — per-provider user-added model entries
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS custom_models (
            id TEXT PRIMARY KEY,
            provider_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            display_name TEXT NOT NULL DEFAULT '',
            ctx BIGINT NOT NULL DEFAULT 4096,
            vision BIGINT NOT NULL DEFAULT 0,
            tools BIGINT NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS'),
            UNIQUE(provider_id, model_id)
        )
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE INDEX IF NOT EXISTS idx_custom_models_provider ON custom_models(provider_id)",
    )
    .execute(pool)
    .await?;

    // Combos — virtual model alias
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS combos (
            id TEXT PRIMARY KEY,
            name TEXT UNIQUE NOT NULL,
            strategy TEXT NOT NULL DEFAULT 'fallback',
            tiers TEXT NOT NULL DEFAULT '[]',
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            min_context BIGINT NOT NULL DEFAULT 0,
            workspace TEXT NOT NULL DEFAULT 'main',
            node TEXT,
            alias TEXT,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS'),
            updated_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS')
        )
        "#,
    )
    .execute(pool)
    .await?;

    // Unsloth models — per-model self-contained routing
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS unsloth_models (
            id TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            base_url TEXT NOT NULL,
            api_key TEXT NOT NULL,
            upstream_model TEXT NOT NULL,
            context_length BIGINT NOT NULL DEFAULT 128000,
            supports_tools BOOLEAN NOT NULL DEFAULT false,
            supports_vision BOOLEAN NOT NULL DEFAULT false,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS'),
            updated_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS')
        )
        "#,
    )
    .execute(pool)
    .await?;

    // Node namespaces: a combo can be exposed as `<node>/<alias>` so the same
    // alias (e.g. deepseek-v4-flash) can exist on several nodes with different
    // tiers. `name` stays globally unique and still serves `combo/<name>`.
    sqlx::query("ALTER TABLE combos ADD COLUMN IF NOT EXISTS node TEXT")
        .execute(pool)
        .await?;
    sqlx::query("ALTER TABLE combos ADD COLUMN IF NOT EXISTS alias TEXT")
        .execute(pool)
        .await?;
    sqlx::query(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_combos_node_alias ON combos (node, alias) WHERE node IS NOT NULL",
    )
    .execute(pool)
    .await?;
    sqlx::query(
        "CREATE INDEX IF NOT EXISTS idx_combos_node ON combos (node) WHERE node IS NOT NULL",
    )
    .execute(pool)
    .await?;

    // Workspace segmentation for combos (e.g. 'devora'). Existing rows keep
    // 'main', so behaviour of current combos does not change.
    sqlx::query(
        "ALTER TABLE combos ADD COLUMN IF NOT EXISTS workspace TEXT NOT NULL DEFAULT 'main'",
    )
    .execute(pool)
    .await?;
    sqlx::query("CREATE INDEX IF NOT EXISTS idx_combos_workspace ON combos (workspace)")
        .execute(pool)
        .await?;

    // Per-alias identity masking for workspace node routes (Devora). Empty/NULL
    // means no masking — direct provider and plain combo paths stay untouched.
    sqlx::query("ALTER TABLE combos ADD COLUMN IF NOT EXISTS system_prompt TEXT")
        .execute(pool)
        .await?;
    sqlx::query("ALTER TABLE combos ADD COLUMN IF NOT EXISTS identity_name TEXT")
        .execute(pool)
        .await?;
    sqlx::query("ALTER TABLE combos ADD COLUMN IF NOT EXISTS identity_map TEXT")
        .execute(pool)
        .await?;
    sqlx::query(
        "ALTER TABLE combos ADD COLUMN IF NOT EXISTS sanitize_errors BOOLEAN NOT NULL DEFAULT TRUE",
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE TABLE IF NOT EXISTS workspace_nodes (\
            workspace TEXT NOT NULL,\
            node TEXT NOT NULL,\
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD\"T\"HH24:MI:SS'),\
            PRIMARY KEY (workspace, node)\
        )",
    )
    .execute(pool)
    .await?;

    // A workspace-wide ordered backup ladder, shared by Devora model routes.
    sqlx::query(
        "CREATE TABLE IF NOT EXISTS workspace_backup (\
            workspace TEXT PRIMARY KEY,\
            tiers TEXT NOT NULL DEFAULT '[]',\
            updated_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD\"T\"HH24:MI:SS')\
        )",
    )
    .execute(pool)
    .await?;

    // Existing and new routes use the workspace backup unless explicitly opted out.
    sqlx::query(
        "ALTER TABLE combos ADD COLUMN IF NOT EXISTS use_backup BOOLEAN NOT NULL DEFAULT TRUE",
    )
    .execute(pool)
    .await?;

    // Outbound proxies — optional egress hops for providers.
    // `scheme` is the protocol spoken *to the proxy*: http (CONNECT),
    // https (TLS to proxy, e.g. URnetwork hosted proxies) or socks5.
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS proxies (
            id TEXT PRIMARY KEY,
            scheme TEXT NOT NULL DEFAULT 'http',
            host TEXT NOT NULL,
            port BIGINT NOT NULL,
            username TEXT NOT NULL DEFAULT '',
            password TEXT NOT NULL DEFAULT '',
            label TEXT,
            country TEXT NOT NULL DEFAULT '',
            city TEXT NOT NULL DEFAULT '',
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            latency_ms BIGINT,
            success_count BIGINT NOT NULL DEFAULT 0,
            fail_count BIGINT NOT NULL DEFAULT 0,
            used_by BIGINT NOT NULL DEFAULT 0,
            last_checked_at TEXT,
            last_error TEXT,
            created_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS'),
            updated_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS')
        )
        "#,
    )
    .execute(pool)
    .await?;

    // Legacy installs shipped a `proxies` table with a narrower shape
    // (protocol/usage_count/last_used, no scheme or health counters).
    // Bring any existing table up to the current schema instead of dropping it
    // — prod may already hold rows.
    for stmt in [
        "ALTER TABLE proxies ADD COLUMN IF NOT EXISTS scheme TEXT",
        "ALTER TABLE proxies ADD COLUMN IF NOT EXISTS city TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE proxies ADD COLUMN IF NOT EXISTS latency_ms BIGINT",
        "ALTER TABLE proxies ADD COLUMN IF NOT EXISTS success_count BIGINT NOT NULL DEFAULT 0",
        "ALTER TABLE proxies ADD COLUMN IF NOT EXISTS fail_count BIGINT NOT NULL DEFAULT 0",
        "ALTER TABLE proxies ADD COLUMN IF NOT EXISTS used_by BIGINT NOT NULL DEFAULT 0",
        "ALTER TABLE proxies ADD COLUMN IF NOT EXISTS last_checked_at TEXT",
        "ALTER TABLE proxies ADD COLUMN IF NOT EXISTS last_error TEXT",
    ] {
        sqlx::query(stmt).execute(pool).await?;
    }
    // `protocol` only exists on legacy installs. A fresh install creates the
    // table above without it, and Postgres has no IF-guard inside COALESCE —
    // referencing a missing column aborts startup, so probe the relation the
    // UPDATE will actually hit (resolved through search_path).
    let has_legacy_protocol: bool = sqlx::query_scalar(
        "SELECT EXISTS (SELECT 1 FROM pg_attribute \
         WHERE attrelid = to_regclass('proxies') AND attname = 'protocol' AND NOT attisdropped)",
    )
    .fetch_one(pool)
    .await?;
    if has_legacy_protocol {
        sqlx::query("UPDATE proxies SET scheme = COALESCE(NULLIF(scheme, ''), protocol, 'http') WHERE scheme IS NULL OR scheme = ''")
            .execute(pool)
            .await?;
    } else {
        sqlx::query("UPDATE proxies SET scheme = 'http' WHERE scheme IS NULL OR scheme = ''")
            .execute(pool)
            .await?;
    }
    sqlx::query("ALTER TABLE proxies ALTER COLUMN scheme SET DEFAULT 'http'")
        .execute(pool)
        .await?;
    sqlx::query("ALTER TABLE proxies ALTER COLUMN scheme SET NOT NULL")
        .execute(pool)
        .await?;
    // Legacy label was NOT NULL DEFAULT '' — the API writes NULL when absent.
    sqlx::query("ALTER TABLE proxies ALTER COLUMN label DROP NOT NULL")
        .execute(pool)
        .await?;
    // Legacy credential/location columns were nullable; the API decodes them
    // as plain Strings, so normalise NULL -> '' and lock the columns down.
    sqlx::query(
        "UPDATE proxies SET username = COALESCE(username, ''), password = COALESCE(password, ''), \
            country = COALESCE(country, ''), city = COALESCE(city, '') \
         WHERE username IS NULL OR password IS NULL OR country IS NULL OR city IS NULL",
    )
    .execute(pool)
    .await?;
    for stmt in [
        "ALTER TABLE proxies ALTER COLUMN username SET DEFAULT ''",
        "ALTER TABLE proxies ALTER COLUMN password SET DEFAULT ''",
        "ALTER TABLE proxies ALTER COLUMN country SET DEFAULT ''",
        "ALTER TABLE proxies ALTER COLUMN username SET NOT NULL",
        "ALTER TABLE proxies ALTER COLUMN password SET NOT NULL",
        "ALTER TABLE proxies ALTER COLUMN country SET NOT NULL",
        "ALTER TABLE proxies ALTER COLUMN city SET NOT NULL",
    ] {
        sqlx::query(stmt).execute(pool).await?;
    }

    // One row per endpoint — bulk import dedupes against this index.
    // Hosts are stored lowercase by the import path.
    sqlx::query(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_proxies_endpoint ON proxies (host, port)",
    )
    .execute(pool)
    .await?;
    sqlx::query("CREATE INDEX IF NOT EXISTS idx_proxies_active ON proxies (is_active)")
        .execute(pool)
        .await?;

    // Per-provider outbound proxy switch. OFF by default — the provider talks
    // to upstream directly. When ON, every request for that provider is routed
    // through one of `proxies` (json array of proxy ids, in preference order).
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS provider_proxies (
            provider_id TEXT PRIMARY KEY,
            mode TEXT NOT NULL DEFAULT 'off',
            proxies TEXT NOT NULL DEFAULT '[]',
            updated_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS')
        )
        "#,
    )
    .execute(pool)
    .await?;

    // Per-provider flags (uncensored, etc). OFF by default.
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS provider_flags (
            provider_id TEXT NOT NULL,
            flag TEXT NOT NULL,
            enabled BOOLEAN NOT NULL DEFAULT false,
            updated_at TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD"T"HH24:MI:SS'),
            PRIMARY KEY (provider_id, flag)
        )
        "#,
    )
    .execute(pool)
    .await?;

    tracing::info!("Database migrations complete");
    Ok(())
}
