# syntax=docker/dockerfile:1
# ---- stage 1: production Composer dependencies -------------------------------------------
FROM composer:2 AS vendor
WORKDIR /app
COPY composer.json composer.lock* ./
RUN composer install --no-dev --no-interaction --no-progress --prefer-dist \
        --optimize-autoloader --no-scripts

# ---- stage 2: runtime (Apache + mod_php) --------------------------------------------------
FROM php:8.3-apache AS runtime
LABEL org.opencontainers.image.title="miniboone-backend-php" \
      org.opencontainers.image.description="PHP API tier: users, event catalogue, orchestration to the ML service"

# curl and pdo_sqlite are compiled into the official image; production php.ini + quiet Apache.
RUN mv "$PHP_INI_DIR/php.ini-production" "$PHP_INI_DIR/php.ini" \
 && printf 'ServerTokens Prod\nServerSignature Off\n' > /etc/apache2/conf-available/hardening.conf \
 && a2enconf hardening \
 && rm -f /etc/apache2/sites-enabled/000-default.conf
COPY docker/apache-vhost.conf /etc/apache2/sites-enabled/app.conf

WORKDIR /var/www/html
COPY --from=vendor /app/vendor ./vendor
COPY composer.json ./
COPY src ./src
COPY public ./public
COPY data ./data

# SQLite lives on a volume (compose: php-data) so accounts and submissions survive restarts.
RUN mkdir -p /var/www/data && chown -R www-data:www-data /var/www/data
ENV DB_PATH=/var/www/data/app.sqlite \
    EVENTS_FILE=/var/www/html/data/events.json \
    ML_SERVICE_URL=http://ml-service:8000

EXPOSE 80
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=5 \
    CMD curl -fsS http://localhost/api/health || exit 1
