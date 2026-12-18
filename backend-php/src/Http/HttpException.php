<?php

declare(strict_types=1);

namespace App\Http;

/** An error that is safe to show to the API client. */
class HttpException extends \RuntimeException
{
    /**
     * @param array<string,mixed> $details
     */
    public function __construct(
        public readonly int $status,
        string $message,
        public readonly array $details = [],
    ) {
        parent::__construct($message, $status);
    }
}
