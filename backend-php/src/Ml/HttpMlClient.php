<?php

declare(strict_types=1);

namespace App\Ml;

use App\Http\HttpException;

/** Calls the Flask research service over the Docker network (http://ml-service:8000). */
final class HttpMlClient implements MlClient
{
    public function __construct(
        private readonly string $baseUrl,
        private readonly int $timeoutSeconds = 20,
    ) {
    }

    public function compare(array $features, array $offline): array
    {
        return $this->request('POST', '/compare', ['features' => $features, 'offline' => $offline]);
    }

    public function health(): array
    {
        return $this->request('GET', '/health');
    }

    /**
     * @param array<string,mixed>|null $payload
     *
     * @return array<string,mixed>
     */
    private function request(string $method, string $path, ?array $payload = null): array
    {
        $ch = curl_init($this->baseUrl . $path);
        if ($ch === false) {
            throw new HttpException(502, 'Research service is unavailable.');
        }
        $options = [
            CURLOPT_RETURNTRANSFER => true,
            CURLOPT_CONNECTTIMEOUT => 3,
            CURLOPT_TIMEOUT => $this->timeoutSeconds,
            CURLOPT_HTTPHEADER => ['Accept: application/json', 'Content-Type: application/json'],
            CURLOPT_CUSTOMREQUEST => $method,
        ];
        if ($payload !== null) {
            $options[CURLOPT_POSTFIELDS] = json_encode($payload, JSON_THROW_ON_ERROR);
        }
        curl_setopt_array($ch, $options);

        $body = curl_exec($ch);
        $status = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
        curl_close($ch);

        if (!is_string($body) || $status === 0) {
            throw new HttpException(502, 'Research service is unreachable.');
        }
        $data = json_decode($body, true);
        $data = is_array($data) ? $data : [];

        if ($status === 400) {
            /** @var array<string,mixed> $data */
            throw new HttpException(422, 'The research model rejected the input.', ['model_error' => $data]);
        }
        if ($status >= 400) {
            throw new HttpException(502, 'Research service returned an error.', ['upstream_status' => $status]);
        }

        /** @var array<string,mixed> $data */
        return $data;
    }
}
