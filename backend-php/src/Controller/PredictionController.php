<?php

declare(strict_types=1);

namespace App\Controller;

use App\Auth\AuthService;
use App\Catalog\EventRepository;
use App\Http\HttpException;
use App\Http\Request;
use App\Http\Response;
use App\Ml\MlClient;

/**
 * Research workflow: take an event (from the catalogue and/or typed feature values), switch some
 * sensors off, ask the Python models for baseline vs dropout-trained predictions, and optionally
 * store the outcome as a submission that belongs to the logged-in user.
 */
final class PredictionController
{
    public function __construct(
        private readonly MlClient $ml,
        private readonly EventRepository $events,
        private readonly AuthService $auth,
        private readonly \PDO $db,
    ) {
    }

    /** Public: compare models, nothing is stored. */
    public function compare(Request $request): Response
    {
        [$features, $offline] = $this->resolve($request->jsonObject());

        return Response::json($this->ml->compare($features, $offline));
    }

    /** Authenticated: compare and store the result. */
    public function submit(Request $request): Response
    {
        $user = $this->auth->authenticate($request);
        $body = $request->jsonObject();
        [$features, $offline] = $this->resolve($body);
        $result = $this->ml->compare($features, $offline);

        $eventId = isset($body['event_id']) && is_string($body['event_id']) ? $body['event_id'] : null;
        $now = gmdate('c');
        $this->db->prepare(
            'INSERT INTO submissions (user_id, event_id, offline_json, result_json, created_at)
             VALUES (:u, :e, :o, :r, :t)'
        )->execute([
            'u' => $user['id'],
            'e' => $eventId,
            'o' => json_encode($offline, JSON_THROW_ON_ERROR),
            'r' => json_encode($result, JSON_THROW_ON_ERROR),
            't' => $now,
        ]);

        return Response::json([
            'id' => (int) $this->db->lastInsertId(),
            'event_id' => $eventId,
            'offline' => $offline,
            'created_at' => $now,
            'result' => $result,
        ], 201);
    }

    public function history(Request $request): Response
    {
        $user = $this->auth->authenticate($request);
        $stmt = $this->db->prepare(
            'SELECT id, event_id, offline_json, result_json, created_at FROM submissions
             WHERE user_id = :u ORDER BY id DESC LIMIT 100'
        );
        $stmt->execute(['u' => $user['id']]);

        $items = [];
        foreach ($stmt->fetchAll() as $row) {
            $items[] = $this->present($row);
        }

        return Response::json(['items' => $items, 'total' => count($items)]);
    }

    public function show(Request $request): Response
    {
        $user = $this->auth->authenticate($request);
        $stmt = $this->db->prepare(
            'SELECT id, event_id, offline_json, result_json, created_at FROM submissions
             WHERE id = :id AND user_id = :u'
        );
        $stmt->execute(['id' => (int) ($request->attributes['id'] ?? 0), 'u' => $user['id']]);
        $row = $stmt->fetch();
        if (!is_array($row)) {
            throw new HttpException(404, 'Submission not found.');
        }

        return Response::json($this->present($row));
    }

    /**
     * @param array<string,mixed> $row
     *
     * @return array<string,mixed>
     */
    private function present(array $row): array
    {
        return [
            'id' => (int) $row['id'],
            'event_id' => $row['event_id'],
            'offline' => json_decode((string) $row['offline_json'], true),
            'result' => json_decode((string) $row['result_json'], true),
            'created_at' => $row['created_at'],
        ];
    }

    /**
     * @param array<string,mixed> $body
     *
     * @return array{0:array<string,float|int>,1:list<string>}
     */
    private function resolve(array $body): array
    {
        $features = [];
        $errors = [];

        if (isset($body['event_id'])) {
            $event = is_string($body['event_id']) ? $this->events->find($body['event_id']) : null;
            if ($event === null) {
                throw new HttpException(404, 'Event not found.');
            }
            $features = $event['features'];
        }

        if (isset($body['features'])) {
            if (!is_array($body['features']) || ($body['features'] !== [] && array_is_list($body['features']))) {
                throw new HttpException(422, 'features must be an object of numbers.');
            }
            foreach ($body['features'] as $name => $value) {
                if (!(is_int($value) || is_float($value)) || (is_float($value) && !is_finite($value))) {
                    $errors[(string) $name] = 'Must be a finite number.';
                    continue;
                }
                $features[(string) $name] = $value;
            }
        }

        if ($errors !== []) {
            throw new HttpException(422, 'Validation failed.', ['fields' => $errors]);
        }
        if ($features === []) {
            throw new HttpException(422, 'Provide event_id and/or features.');
        }

        $offline = [];
        if (isset($body['offline'])) {
            if (!is_array($body['offline']) || !array_is_list($body['offline']) || count($body['offline']) > 100) {
                throw new HttpException(422, 'offline must be a list of sensor names.');
            }
            foreach ($body['offline'] as $name) {
                if (!is_string($name) || $name === '') {
                    throw new HttpException(422, 'offline must be a list of sensor names.');
                }
                $offline[] = $name;
            }
            $offline = array_values(array_unique($offline));
        }

        return [$features, $offline];
    }
}
