<?php

declare(strict_types=1);

namespace Tests\Unit;

use App\Http\HttpException;
use App\Http\Request;
use App\Http\Response;
use App\Http\Router;
use PHPUnit\Framework\TestCase;

final class RouterTest extends TestCase
{
    public function testMatchesStaticAndParameterisedRoutes(): void
    {
        $router = new Router();
        $router->add('GET', '/ping', static fn (Request $r): Response => Response::json(['pong' => true]));
        $router->add('GET', '/events/{id}', static fn (Request $r): Response => Response::json(['id' => $r->attributes['id']]));

        $this->assertSame(['pong' => true], $router->dispatch(new Request('GET', '/ping'))->decoded());
        $this->assertSame(['id' => 'evt-001'], $router->dispatch(new Request('GET', '/events/evt-001'))->decoded());
    }

    public function testUnknownPathIsNotFound(): void
    {
        $this->expectException(HttpException::class);
        (new Router())->dispatch(new Request('GET', '/nope'));
    }

    public function testWrongMethodReturns405WithAllowHeader(): void
    {
        $router = new Router();
        $router->add('GET', '/ping', static fn (Request $r): Response => Response::json([]));

        $response = $router->dispatch(new Request('POST', '/ping'));

        $this->assertSame(405, $response->status);
        $this->assertSame('GET', $response->headers['Allow']);
    }
}
