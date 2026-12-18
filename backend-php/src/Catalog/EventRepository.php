<?php

declare(strict_types=1);

namespace App\Catalog;

/**
 * Catalogue of labelled MiniBooNE events (the "records" of the application).
 * Loaded from a JSON file so the catalogue can be regenerated from the research dataset
 * with dataset/make_catalog.py.
 *
 * @phpstan-type Event array{id:string,label:string,y:int,description:string,features:array<string,float|int>}
 */
final class EventRepository
{
    /** @var list<Event>|null */
    private ?array $events = null;

    public function __construct(private readonly string $file)
    {
    }

    /**
     * @return list<Event>
     */
    public function all(): array
    {
        if ($this->events === null) {
            $raw = is_file($this->file) ? file_get_contents($this->file) : false;
            $decoded = $raw !== false ? json_decode($raw, true) : null;
            $events = [];
            if (is_array($decoded)) {
                foreach ($decoded as $item) {
                    if (is_array($item) && isset($item['id'], $item['label'], $item['features']) && is_array($item['features'])) {
                        $label = (string) $item['label'];
                        $events[] = [
                            'id' => (string) $item['id'],
                            'label' => $label,
                            'y' => $label === 'signal' ? 1 : 0,
                            'description' => (string) ($item['description'] ?? ''),
                            'features' => $item['features'],
                        ];
                    }
                }
            }
            $this->events = $events;
        }

        return $this->events;
    }

    /**
     * @return array{items:list<array{id:string,label:string,y:int,description:string,preview:array<string,float|int>}>,total:int}
     */
    public function page(?string $label, int $limit, int $offset): array
    {
        $filtered = array_values(array_filter(
            $this->all(),
            static fn (array $e): bool => $label === null || $e['label'] === $label
        ));

        $items = [];
        foreach (array_slice($filtered, $offset, $limit) as $event) {
            $items[] = [
                'id' => $event['id'],
                'label' => $event['label'],
                'y' => $event['y'],
                'description' => $event['description'],
                'preview' => array_slice($event['features'], 0, 5, true),
            ];
        }

        return ['items' => $items, 'total' => count($filtered)];
    }

    /**
     * @return Event|null
     */
    public function find(string $id): ?array
    {
        foreach ($this->all() as $event) {
            if ($event['id'] === $id) {
                return $event;
            }
        }

        return null;
    }
}
