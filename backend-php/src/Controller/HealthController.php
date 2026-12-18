<?php

declare(strict_types=1);

namespace App\Controller;

use App\Http\HttpException;
use App\Http\Request;
use App\Http\Response;
use App\Ml\MlClient;

final class HealthController
{
    public function __construct(private readonly MlClient $ml)
    {
    }

    public function health(Request $request): Response
    {
        $ml = ['reachable' => false];
        try {
            $info = $this->ml->health();
            $ml = [
                'reachable' => true,
                'model_loaded' => (bool) ($info['model_loaded'] ?? false),
                'model_id' => $info['model_id'] ?? null,
                'models' => $info['models'] ?? [],
                'features' => $info['features'] ?? null,
            ];
        } catch (HttpException) {
            // The PHP tier is still up; report the research tier as unreachable.
        }

        return Response::json([
            'status' => $ml['reachable'] ? 'ok' : 'degraded',
            'service' => 'php-api',
            'php_version' => PHP_VERSION,
            'ml' => $ml,
        ]);
    }
}
