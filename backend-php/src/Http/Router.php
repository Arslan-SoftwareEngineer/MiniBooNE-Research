<?php

declare(strict_types=1);

namespace App\Http;

/** Tiny method + path router. Patterns look like /events/{id}. */
final class Router
{
    /** @var list<array{method:string,regex:string,handler:callable(Request):Response}> */
    private array $routes = [];

    /**
     * @param callable(Request):Response $handler
     */
    public function add(string $method, string $pattern, callable $handler): void
    {
        $regex = '#^' . preg_replace('#\{(\w+)\}#', '(?P<$1>[^/]+)', $pattern) . '/?$#';
        $this->routes[] = ['method' => strtoupper($method), 'regex' => (string) $regex, 'handler' => $handler];
    }

    public function dispatch(Request $request): Response
    {
        $allowed = [];
        foreach ($this->routes as $route) {
            if (preg_match($route['regex'], $request->path, $matches) !== 1) {
                continue;
            }
            if ($route['method'] !== $request->method) {
                $allowed[] = $route['method'];
                continue;
            }
            $params = [];
            foreach ($matches as $key => $value) {
                if (is_string($key)) {
                    $params[$key] = rawurldecode($value);
                }
            }
            $request->attributes = $params;

            return ($route['handler'])($request);
        }

        if ($allowed !== []) {
            return Response::json(['error' => 'Method not allowed.'], 405)
                ->withHeader('Allow', implode(', ', array_unique($allowed)));
        }

        throw new HttpException(404, 'Not found.');
    }
}
