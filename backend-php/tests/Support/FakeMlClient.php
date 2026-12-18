<?php

declare(strict_types=1);

namespace Tests\Support;

use App\Http\HttpException;
use App\Ml\MlClient;

/** Deterministic stand-in for the Python service, so PHP tests need no network. */
final class FakeMlClient implements MlClient
{
    /** @var list<array{features:array<string,float|int>,offline:list<string>}> */
    public array $calls = [];

    public bool $down = false;

    public function compare(array $features, array $offline): array
    {
        if ($this->down) {
            throw new HttpException(502, 'Research service is unreachable.');
        }
        $this->calls[] = ['features' => $features, 'offline' => $offline];
        $reading = static fn (float $p): array => [
            'prediction' => (int) ($p >= 0.5),
            'label' => $p >= 0.5 ? 'signal (electron neutrino)' : 'background (muon neutrino)',
            'probability_signal' => $p,
            'probabilities' => [1 - $p, $p],
        ];

        return [
            'models' => [
                'baseline' => ['intact' => $reading(0.97), 'degraded' => $reading($offline === [] ? 0.97 : 0.41)],
                'robust' => ['intact' => $reading(0.96), 'degraded' => $reading(0.93)],
            ],
            'offline' => $offline,
            'n_offline' => count($offline),
            'model_id' => 'fake-model',
            'disclaimer' => 'test double',
        ];
    }

    public function health(): array
    {
        if ($this->down) {
            throw new HttpException(502, 'Research service is unreachable.');
        }

        return ['status' => 'ok', 'model_loaded' => true, 'model_id' => 'fake-model', 'models' => ['baseline', 'robust'], 'features' => 50];
    }
}
