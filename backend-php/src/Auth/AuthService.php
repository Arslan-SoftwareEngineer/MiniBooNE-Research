<?php

declare(strict_types=1);

namespace App\Auth;

use App\Http\HttpException;
use App\Http\Request;

/**
 * Registration, login and bearer-token sessions.
 *
 * Passwords are stored with password_hash(); session tokens are random 256-bit values of which
 * only the SHA-256 digest is stored, so a leaked database does not leak usable tokens.
 */
final class AuthService
{
    /** Verified against when the e-mail is unknown, so both failure paths cost the same time. */
    private const DUMMY_HASH = '$2y$10$Xsvq7kRf8UmXeklZSZoNVOAyXQrVavGSvEUuAMqqqB./VjHoiAunm';

    public function __construct(
        private readonly \PDO $db,
        private readonly int $tokenTtlSeconds,
    ) {
    }

    /**
     * @return array{id:int,email:string,name:string}
     */
    public function register(string $email, string $name, string $password): array
    {
        $email = strtolower(trim($email));
        $name = trim($name);

        $errors = [];
        if (strlen($email) > 254 || filter_var($email, FILTER_VALIDATE_EMAIL) === false) {
            $errors['email'] = 'Enter a valid e-mail address.';
        }
        if ($name === '' || mb_strlen($name) > 80) {
            $errors['name'] = 'Name must be 1-80 characters.';
        }
        if (strlen($password) < 8 || strlen($password) > 128) {
            $errors['password'] = 'Password must be 8-128 characters.';
        }
        if ($errors !== []) {
            throw new HttpException(422, 'Validation failed.', ['fields' => $errors]);
        }

        $exists = $this->db->prepare('SELECT 1 FROM users WHERE email = :email');
        $exists->execute(['email' => $email]);
        if ($exists->fetchColumn() !== false) {
            throw new HttpException(409, 'An account with this e-mail already exists.');
        }

        $insert = $this->db->prepare(
            'INSERT INTO users (email, name, password_hash, created_at) VALUES (:email, :name, :hash, :now)'
        );
        $insert->execute([
            'email' => $email,
            'name' => $name,
            'hash' => password_hash($password, PASSWORD_DEFAULT),
            'now' => gmdate('c'),
        ]);

        return ['id' => (int) $this->db->lastInsertId(), 'email' => $email, 'name' => $name];
    }

    /**
     * @return array{token:string,expires_at:int,user:array{id:int,email:string,name:string}}
     */
    public function login(string $email, string $password): array
    {
        $stmt = $this->db->prepare('SELECT id, email, name, password_hash FROM users WHERE email = :email');
        $stmt->execute(['email' => strtolower(trim($email))]);
        $row = $stmt->fetch();

        $hash = is_array($row) && is_string($row['password_hash'] ?? null) ? $row['password_hash'] : self::DUMMY_HASH;
        $valid = password_verify($password, $hash);
        if (!$valid || !is_array($row)) {
            throw new HttpException(401, 'Invalid e-mail or password.');
        }

        $token = bin2hex(random_bytes(32));
        $expires = time() + $this->tokenTtlSeconds;
        $this->db->prepare(
            'INSERT INTO sessions (token_hash, user_id, expires_at, created_at) VALUES (:h, :u, :e, :now)'
        )->execute(['h' => hash('sha256', $token), 'u' => (int) $row['id'], 'e' => $expires, 'now' => gmdate('c')]);

        return [
            'token' => $token,
            'expires_at' => $expires,
            'user' => ['id' => (int) $row['id'], 'email' => (string) $row['email'], 'name' => (string) $row['name']],
        ];
    }

    public function logout(string $token): void
    {
        $this->db->prepare('DELETE FROM sessions WHERE token_hash = :h')->execute(['h' => hash('sha256', $token)]);
    }

    /**
     * @return array{id:int,email:string,name:string}|null
     */
    public function userForToken(string $token): ?array
    {
        $stmt = $this->db->prepare(
            'SELECT u.id, u.email, u.name FROM sessions s JOIN users u ON u.id = s.user_id
             WHERE s.token_hash = :h AND s.expires_at > :now'
        );
        $stmt->execute(['h' => hash('sha256', $token), 'now' => time()]);
        $row = $stmt->fetch();
        if (!is_array($row)) {
            return null;
        }

        return ['id' => (int) $row['id'], 'email' => (string) $row['email'], 'name' => (string) $row['name']];
    }

    /**
     * @return array{id:int,email:string,name:string}
     */
    public function authenticate(Request $request): array
    {
        $token = $request->bearerToken();
        $user = $token !== null ? $this->userForToken($token) : null;
        if ($user === null) {
            throw new HttpException(401, 'Authentication required.');
        }

        return $user;
    }
}
