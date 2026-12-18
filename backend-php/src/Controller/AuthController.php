<?php

declare(strict_types=1);

namespace App\Controller;

use App\Auth\AuthService;
use App\Http\HttpException;
use App\Http\Request;
use App\Http\Response;

final class AuthController
{
    public function __construct(private readonly AuthService $auth)
    {
    }

    public function register(Request $request): Response
    {
        $body = $request->jsonObject();
        $user = $this->auth->register(
            $this->text($body, 'email'),
            $this->text($body, 'name'),
            $this->text($body, 'password'),
        );

        return Response::json(['user' => $user], 201);
    }

    public function login(Request $request): Response
    {
        $body = $request->jsonObject();

        return Response::json($this->auth->login($this->text($body, 'email'), $this->text($body, 'password')));
    }

    public function logout(Request $request): Response
    {
        $this->auth->authenticate($request);
        $token = $request->bearerToken();
        if ($token !== null) {
            $this->auth->logout($token);
        }

        return Response::empty();
    }

    public function me(Request $request): Response
    {
        return Response::json(['user' => $this->auth->authenticate($request)]);
    }

    /**
     * @param array<string,mixed> $body
     */
    private function text(array $body, string $key): string
    {
        $value = $body[$key] ?? '';
        if (!is_string($value)) {
            throw new HttpException(422, 'Validation failed.', ['fields' => [$key => 'Must be a string.']]);
        }

        return $value;
    }
}
