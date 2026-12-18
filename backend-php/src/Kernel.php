<?php

declare(strict_types=1);

namespace App;

use App\Auth\AuthService;
use App\Catalog\EventRepository;
use App\Controller\AuthController;
use App\Controller\EventController;
use App\Controller\HealthController;
use App\Controller\PredictionController;
use App\Db\Database;
use App\Http\HttpException;
use App\Http\Request;
use App\Http\Response;
use App\Http\Router;
use App\Ml\HttpMlClient;
use App\Ml\MlClient;
use App\Support\Config;

/** Wires the application together and turns a Request into a Response (CORS, errors, routing). */
final class Kernel
{
    private readonly Router $router;

    /**
     * @param list<string> $corsOrigins
     */
    public function __construct(
        private readonly array $corsOrigins,
        \PDO $db,
        MlClient $ml,
        EventRepository $events,
        int $tokenTtlSeconds = 86400,
    ) {
        $auth = new AuthService($db, $tokenTtlSeconds);
        $authC = new AuthController($auth);
        $eventC = new EventController($events);
        $predC = new PredictionController($ml, $events, $auth, $db);
        $healthC = new HealthController($ml);

        $r = new Router();
        $r->add('GET', '/health', $healthC->health(...));
        $r->add('POST', '/auth/register', $authC->register(...));
        $r->add('POST', '/auth/login', $authC->login(...));
        $r->add('POST', '/auth/logout', $authC->logout(...));
        $r->add('GET', '/auth/me', $authC->me(...));
        $r->add('GET', '/events', $eventC->index(...));
        $r->add('GET', '/events/{id}', $eventC->show(...));
        $r->add('POST', '/compare', $predC->compare(...));
        $r->add('POST', '/submissions', $predC->submit(...));
        $r->add('GET', '/submissions', $predC->history(...));
        $r->add('GET', '/submissions/{id}', $predC->show(...));
        $this->router = $r;
    }

    public static function boot(Config $config): self
    {
        return new self(
            $config->corsOrigins,
            Database::connect($config->dbDsn),
            new HttpMlClient($config->mlBaseUrl, $config->mlTimeoutSeconds),
            new EventRepository($config->eventsFile),
            $config->tokenTtlSeconds,
        );
    }

    public function handle(Request $request): Response
    {
        try {
            $request = $this->withoutApiPrefix($request);
            $response = $request->method === 'OPTIONS' ? Response::empty() : $this->router->dispatch($request);
        } catch (HttpException $e) {
            $response = Response::json(['error' => $e->getMessage()] + $e->details, $e->status);
        } catch (\Throwable $e) {
            error_log('Unhandled error: ' . $e::class . ': ' . $e->getMessage());
            $response = Response::json(['error' => 'Internal server error.'], 500);
        }

        return $this->decorate($request, $response);
    }

    private function withoutApiPrefix(Request $request): Request
    {
        $path = $request->path;
        if ($path === '/api' || str_starts_with($path, '/api/')) {
            $path = substr($path, 4) ?: '/';
        }

        return new Request($request->method, $path, $request->query, $request->headers, $request->rawBody);
    }

    private function decorate(Request $request, Response $response): Response
    {
        $response = $response
            ->withHeader('X-Content-Type-Options', 'nosniff')
            ->withHeader('Cache-Control', 'no-store');

        $origin = $request->header('origin');
        if ($origin !== null && (in_array('*', $this->corsOrigins, true) || in_array($origin, $this->corsOrigins, true))) {
            $response = $response
                ->withHeader('Access-Control-Allow-Origin', $origin)
                ->withHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization')
                ->withHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
                ->withHeader('Access-Control-Max-Age', '600')
                ->withHeader('Vary', 'Origin');
        }

        return $response;
    }
}
