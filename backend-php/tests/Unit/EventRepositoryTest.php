<?php

declare(strict_types=1);

namespace Tests\Unit;

use App\Catalog\EventRepository;
use PHPUnit\Framework\TestCase;

final class EventRepositoryTest extends TestCase
{
    private function repo(): EventRepository
    {
        return new EventRepository(dirname(__DIR__, 2) . '/data/events.json');
    }

    public function testShippedCatalogueIsWellFormed(): void
    {
        $events = $this->repo()->all();

        $this->assertGreaterThan(0, count($events));
        foreach ($events as $event) {
            $this->assertCount(50, $event['features']);
            $this->assertSame($event['label'] === 'signal' ? 1 : 0, $event['y']);
        }
    }

    public function testPaginationAndLabelFilter(): void
    {
        $repo = $this->repo();
        $all = $repo->page(null, 100, 0);
        $signals = $repo->page('signal', 100, 0);

        $this->assertSame(count($repo->all()), $all['total']);
        $this->assertGreaterThan(0, $signals['total']);
        foreach ($signals['items'] as $item) {
            $this->assertSame('signal', $item['label']);
            $this->assertCount(5, $item['preview']);
        }
        $this->assertCount(2, $repo->page(null, 2, 1)['items']);
    }

    public function testFindAndMissing(): void
    {
        $repo = $this->repo();

        $this->assertNotNull($repo->find('evt-001'));
        $this->assertNull($repo->find('evt-999'));
    }

    public function testMissingFileGivesEmptyCatalogue(): void
    {
        $this->assertSame([], (new EventRepository('/definitely/not/here.json'))->all());
    }
}
