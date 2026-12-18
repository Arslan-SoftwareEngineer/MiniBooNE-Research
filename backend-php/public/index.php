<?php

declare(strict_types=1);

use App\Http\Request;
use App\Kernel;
use App\Support\Config;

require dirname(__DIR__) . '/vendor/autoload.php';

$kernel = Kernel::boot(Config::fromEnv(getenv()));
$kernel->handle(Request::fromGlobals())->send();
