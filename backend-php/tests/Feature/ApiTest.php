<?php

declare(strict_types=1);

namespace Tests\Feature;

use App\Catalog\EventRepository;
use App\Db\Database;
use App\Http\Request;
use App\Http\Response;
use App\Kernel;
use PHPUnit\Framework\TestCase;
use Tests\Support\FakeMlClient;

/** End-to-end through the Kernel (routing, auth, validation, CORS) with an in-memory database. */
final class ApiTest extends TestCase
{
    private Kernel $kernel;
    private FakeMlClient $ml;

    protected function setUp(): void
    {
        $this->ml = new FakeMlClient();
        $this->kernel = new Kernel(
            ['http://localhost:4200'],
            Database::connect('sqlite::memory:'),
            $this->ml,
            new EventRepository(dirname(__DIR__, 2) . '/data/events.json'),
        );
    }

    /**
     * @param array<string,mixed>|null $body
     * @param array<string,string>     $headers
     * @param array<string,string>     $query
     */
    private function call(string $method, string $path, ?array $body = null, array $headers = [], array $query = []): Response
    {
        $raw = $body === null ? '' : json_encode($body, JSON_THROW_ON_ERROR);

        return $this->kernel->handle(new Request($method, $path, $query, $headers, $raw));
    }

    /** @return array<string,string> */
    private function login(): array
    {
        $this->call('POST', '/api/auth/register', ['email' => 'stu@uni.edu', 'name' => 'Stu', 'password' => 'secret-pass']);
        $token = $this->call('POST', '/api/auth/login', ['email' => 'stu@uni.edu', 'password' => 'secret-pass'])->decoded()['token'];

        return ['authorization' => 'Bearer ' . $token];
    }

    public function testHealthReportsBothTiers(): void
    {
        $body = $this->call('GET', '/api/health')->decoded();

        $this->assertSame('ok', $body['status']);
        $this->assertTrue($body['ml']['model_loaded']);
    }

    public function testHealthDegradesWhenModelServiceIsDown(): void
    {
        $this->ml->down = true;
        $response = $this->call('GET', '/api/health');

        $this->assertSame(200, $response->status);
        $this->assertSame('degraded', $response->decoded()['status']);
    }

    public function testRegisterLoginMeFlow(): void
    {
        $this->assertSame(201, $this->call('POST', '/api/auth/register', ['email' => 'a@b.co', 'name' => 'A', 'password' => 'password1'])->status);
        $this->assertSame(409, $this->call('POST', '/api/auth/register', ['email' => 'a@b.co', 'name' => 'A', 'password' => 'password1'])->status);
        $this->assertSame(401, $this->call('POST', '/api/auth/login', ['email' => 'a@b.co', 'password' => 'nope-nope'])->status);

        $headers = $this->login();
        $me = $this->call('GET', '/api/auth/me', null, $headers);
        $this->assertSame(200, $me->status);
        $this->assertSame('stu@uni.edu', $me->decoded()['user']['email']);
        $this->assertSame(401, $this->call('GET', '/api/auth/me')->status);
    }

    public function testValidationAndBadJson(): void
    {
        $this->assertSame(422, $this->call('POST', '/api/auth/register', ['email' => 'x', 'name' => 'A', 'password' => 'p'])->status);
        $bad = $this->kernel->handle(new Request('POST', '/api/auth/login', [], [], '{not json'));
        $this->assertSame(400, $bad->status);
        $this->assertSame(404, $this->call('GET', '/api/does-not-exist')->status);
    }

    public function testCatalogueListAndDetails(): void
    {
        $list = $this->call('GET', '/api/events', null, [], ['label' => 'signal', 'limit' => '2'])->decoded();
        $this->assertCount(2, $list['items']);
        $this->assertSame('signal', $list['items'][0]['label']);

        $detail = $this->call('GET', '/api/events/evt-001');
        $this->assertSame(200, $detail->status);
        $this->assertCount(50, $detail->decoded()['event']['features']);
        $this->assertSame(404, $this->call('GET', '/api/events/evt-404')->status);
        $this->assertSame(422, $this->call('GET', '/api/events', null, [], ['label' => 'bogus'])->status);
    }

    public function testCompareUsesCatalogueEventAndOfflineSensors(): void
    {
        $response = $this->call('POST', '/api/compare', ['event_id' => 'evt-001', 'offline' => ['ParticleID_0', 'ParticleID_16']]);

        $this->assertSame(200, $response->status);
        $this->assertSame(2, $response->decoded()['n_offline']);
        $this->assertCount(50, $this->ml->calls[0]['features']);
        $this->assertSame(['ParticleID_0', 'ParticleID_16'], $this->ml->calls[0]['offline']);
    }

    public function testCompareRejectsBadInput(): void
    {
        $this->assertSame(422, $this->call('POST', '/api/compare', [])->status);
        $this->assertSame(404, $this->call('POST', '/api/compare', ['event_id' => 'nope'])->status);
        $this->assertSame(422, $this->call('POST', '/api/compare', ['features' => ['ParticleID_0' => 'abc']])->status);
        $this->assertSame(422, $this->call('POST', '/api/compare', ['event_id' => 'evt-001', 'offline' => 'all'])->status);
    }

    public function testModelServiceOutageIsReportedAs502(): void
    {
        $this->ml->down = true;

        $this->assertSame(502, $this->call('POST', '/api/compare', ['event_id' => 'evt-001'])->status);
    }

    public function testSubmissionRequiresLoginAndIsPrivateToTheOwner(): void
    {
        $this->assertSame(401, $this->call('POST', '/api/submissions', ['event_id' => 'evt-001'])->status);

        $alice = $this->login();
        $created = $this->call('POST', '/api/submissions', ['event_id' => 'evt-002', 'offline' => ['ParticleID_1']], $alice);
        $this->assertSame(201, $created->status);
        $id = $created->decoded()['id'];

        $history = $this->call('GET', '/api/submissions', null, $alice)->decoded();
        $this->assertSame(1, $history['total']);
        $this->assertSame('evt-002', $history['items'][0]['event_id']);
        $this->assertSame(200, $this->call('GET', '/api/submissions/' . $id, null, $alice)->status);

        $this->call('POST', '/api/auth/register', ['email' => 'bob@uni.edu', 'name' => 'Bob', 'password' => 'bob-secret1']);
        $bobToken = $this->call('POST', '/api/auth/login', ['email' => 'bob@uni.edu', 'password' => 'bob-secret1'])->decoded()['token'];
        $bob = ['authorization' => 'Bearer ' . $bobToken];
        $this->assertSame(404, $this->call('GET', '/api/submissions/' . $id, null, $bob)->status);
        $this->assertSame(0, $this->call('GET', '/api/submissions', null, $bob)->decoded()['total']);
    }

    public function testLogoutRevokesToken(): void
    {
        $headers = $this->login();

        $this->assertSame(204, $this->call('POST', '/api/auth/logout', null, $headers)->status);
        $this->assertSame(401, $this->call('GET', '/api/auth/me', null, $headers)->status);
    }

    public function testCorsHeadersOnlyForAllowedOrigins(): void
    {
        $ok = $this->call('OPTIONS', '/api/compare', null, ['origin' => 'http://localhost:4200']);
        $this->assertSame(204, $ok->status);
        $this->assertSame('http://localhost:4200', $ok->headers['Access-Control-Allow-Origin']);
        $this->assertStringContainsString('Authorization', $ok->headers['Access-Control-Allow-Headers']);

        $evil = $this->call('GET', '/api/health', null, ['origin' => 'https://evil.example']);
        $this->assertFalse(isset($evil->headers['Access-Control-Allow-Origin']));
    }
}
