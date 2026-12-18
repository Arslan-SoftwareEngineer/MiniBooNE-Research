<?php

declare(strict_types=1);

namespace App\Support;

/**
 * Runtime configuration. Everything comes from environment variables (see .env.example),
 * nothing is hard-coded, so the same image runs locally, in CI and on EC2.
 */
final class Config
{
    /**
     * @param list<string> $corsOrigins
     */
    public function __construct(
        public readonly string $dbDsn,
        public readonly string $mlBaseUrl,
        public readonly array $corsOrigins,
        public readonly string $eventsFile,
        public readonly int $tokenTtlSeconds,
        public readonly int $mlTimeoutSeconds,
    ) {
    }

    /**
     * @param array<string,string|false|null> $env
     */
    public static function fromEnv(array $env): self
    {
        $get = static function (string $key, string $default) use ($env): string {
            $value = $env[$key] ?? null;

            return is_string($value) && $value !== '' ? $value : $default;
        };

        $root = dirname(__DIR__, 2);
        $origins = array_values(array_filter(
            array_map('trim', explode(',', $get('CORS_ORIGINS', ''))),
            static fn (string $origin): bool => $origin !== ''
        ));

        return new self(
            'sqlite:' . $get('DB_PATH', $root . '/var/app.sqlite'),
            rtrim($get('ML_SERVICE_URL', 'http://127.0.0.1:8000'), '/'),
            $origins,
            $get('EVENTS_FILE', $root . '/data/events.json'),
            max(60, (int) $get('TOKEN_TTL_SECONDS', '86400')),
            max(1, (int) $get('ML_TIMEOUT_SECONDS', '20')),
        );
    }
}
