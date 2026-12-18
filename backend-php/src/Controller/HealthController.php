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
        $info = [];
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

        // The Angular client was written against the Flask /health shape, so the model fields
        // are also exposed at the top level (the nested "ml" block stays for the API tests).
        return Response::json([
            'status' => $ml['reachable'] ? 'ok' : 'degraded',
            'service' => 'php-api',
            'php_version' => PHP_VERSION,
            'ml' => $ml,
            'model_loaded' => (bool) ($info['model_loaded'] ?? false),
            'features' => $info['features'] ?? 0,
            'task' => $info['task'] ?? null,
            'models' => $info['models'] ?? [],
            'model_id' => $info['model_id'] ?? null,
            'synthetic' => $info['synthetic'] ?? null,
        ]);
    }
}
