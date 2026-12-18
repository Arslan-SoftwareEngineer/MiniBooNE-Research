<?php

declare(strict_types=1);

namespace App\Ml;

/** The PHP tier talks to the Python research model only through this interface. */
interface MlClient
{
    /**
     * Baseline vs dropout-trained model on the intact and the degraded reading.
     *
     * @param array<string,float|int> $features
     * @param list<string>            $offline  names of sensors that read 0
     *
     * @return array<string,mixed>
     */
    public function compare(array $features, array $offline): array;

    /**
     * @return array<string,mixed>
     */
    public function health(): array;
}
