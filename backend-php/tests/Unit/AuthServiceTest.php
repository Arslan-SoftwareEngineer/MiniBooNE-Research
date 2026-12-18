<?php

declare(strict_types=1);

namespace Tests\Unit;

use App\Auth\AuthService;
use App\Db\Database;
use App\Http\HttpException;
use PHPUnit\Framework\TestCase;

final class AuthServiceTest extends TestCase
{
    private AuthService $auth;
    private \PDO $db;

    protected function setUp(): void
    {
        $this->db = Database::connect('sqlite::memory:');
        $this->auth = new AuthService($this->db, 3600);
    }

    public function testRegisterNormalisesEmailAndStoresHashedPassword(): void
    {
        $user = $this->auth->register('  Ada@Example.COM ', 'Ada', 'correct horse');

        $this->assertSame('ada@example.com', $user['email']);
        $hash = (string) $this->db->query('SELECT password_hash FROM users')->fetchColumn();
        $this->assertNotSame('correct horse', $hash);
        $this->assertTrue(password_verify('correct horse', $hash));
    }

    public function testRegisterRejectsInvalidInput(): void
    {
        try {
            $this->auth->register('not-an-email', '', 'short');
            $this->fail('Expected validation to fail');
        } catch (HttpException $e) {
            $this->assertSame(422, $e->status);
            $this->assertArrayHasKey('email', $e->details['fields']);
            $this->assertArrayHasKey('name', $e->details['fields']);
            $this->assertArrayHasKey('password', $e->details['fields']);
        }
    }

    public function testDuplicateEmailIsConflict(): void
    {
        $this->auth->register('a@b.co', 'A', 'password1');
        $this->expectException(HttpException::class);
        $this->auth->register('A@B.co', 'A2', 'password2');
    }

    public function testLoginIssuesTokenThatResolvesToUserAndLogoutRevokesIt(): void
    {
        $this->auth->register('a@b.co', 'A', 'password1');
        $session = $this->auth->login('a@b.co', 'password1');

        $this->assertSame(64, strlen($session['token']));
        $user = $this->auth->userForToken($session['token']);
        $this->assertNotNull($user);
        $this->assertSame('a@b.co', $user['email']);
        // only a digest of the token is stored
        $stored = (string) $this->db->query('SELECT token_hash FROM sessions')->fetchColumn();
        $this->assertNotSame($session['token'], $stored);

        $this->auth->logout($session['token']);
        $this->assertNull($this->auth->userForToken($session['token']));
    }

    public function testWrongPasswordAndUnknownUserGiveSameError(): void
    {
        $this->auth->register('a@b.co', 'A', 'password1');
        foreach ([['a@b.co', 'wrong-password'], ['ghost@b.co', 'password1']] as [$email, $password]) {
            try {
                $this->auth->login($email, $password);
                $this->fail('Expected login to fail');
            } catch (HttpException $e) {
                $this->assertSame(401, $e->status);
                $this->assertSame('Invalid e-mail or password.', $e->getMessage());
            }
        }
    }

    public function testExpiredTokenIsRejected(): void
    {
        $this->auth->register('a@b.co', 'A', 'password1');
        $session = $this->auth->login('a@b.co', 'password1');
        $this->db->exec('UPDATE sessions SET expires_at = ' . (time() - 1));

        $this->assertNull($this->auth->userForToken($session['token']));
    }
}
