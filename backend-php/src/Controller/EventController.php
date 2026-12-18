<?php

declare(strict_types=1);

namespace App\Controller;

use App\Catalog\EventRepository;
use App\Http\HttpException;
use App\Http\Request;
use App\Http\Response;

final class EventController
{
    public function __construct(private readonly EventRepository $events)
    {
    }

    public function index(Request $request): Response
    {
        $label = $request->query['label'] ?? null;
        if ($label !== null && !in_array($label, ['signal', 'background'], true)) {
            throw new HttpException(422, 'label must be "signal" or "background".');
        }
        $limit = $this->intParam($request, 'limit', 20, 1, 100);
        $offset = $this->intParam($request, 'offset', 0, 0, 1_000_000);

        $page = $this->events->page($label, $limit, $offset);

        return Response::json(['items' => $page['items'], 'total' => $page['total'], 'limit' => $limit, 'offset' => $offset]);
    }

    public function show(Request $request): Response
    {
        $event = $this->events->find($request->attributes['id'] ?? '');
        if ($event === null) {
            throw new HttpException(404, 'Event not found.');
        }

        return Response::json(['event' => $event]);
    }

    private function intParam(Request $request, string $name, int $default, int $min, int $max): int
    {
        $raw = $request->query[$name] ?? null;
        if ($raw === null) {
            return $default;
        }
        if (filter_var($raw, FILTER_VALIDATE_INT) === false) {
            throw new HttpException(422, $name . ' must be an integer.');
        }

        return max($min, min($max, (int) $raw));
    }
}
