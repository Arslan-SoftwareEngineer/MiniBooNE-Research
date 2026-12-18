import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { ApiService, Submission, apiErrorText } from './api.service';
import { DataService } from './data.service';

@Component({
  selector: 'app-account',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
  @if (data.apiState() === 'static' || data.apiState() === 'offline') {
    <p class="note warn" role="alert">The PHP API is not reachable, so accounts are unavailable. Start the stack with <code>docker compose up -d --build</code>.</p>
  } @else if (api.user(); as u) {
    <section class="panel">
      <div class="panel-head">
        <h2>Signed in as {{ u.name }}</h2>
        <button type="button" class="btn ghost" (click)="signOut()">Sign out</button>
      </div>
      <p class="lede">{{ u.email }}. Results you save from the Event catalogue appear here.</p>
      <button type="button" class="btn" (click)="loadHistory()">Refresh my submissions</button>
      @if (history().length) {
        <table class="tbl">
          <thead><tr><th>#</th><th>Event</th><th>Sensors off</th><th>Baseline → degraded</th><th>Dropout-trained → degraded</th><th>Saved (UTC)</th></tr></thead>
          <tbody>
            @for (s of history(); track s.id) {
              <tr>
                <td>{{ s.id }}</td><td><code>{{ s.event_id ?? 'custom' }}</code></td><td class="num">{{ s.offline.length }}</td>
                <td>{{ pair(s, 'baseline') }}</td><td>{{ pair(s, 'robust') }}</td><td>{{ s.created_at.slice(0, 19).replace('T', ' ') }}</td>
              </tr>
            }
          </tbody>
        </table>
      } @else if (loaded()) { <p class="fine">No saved submissions yet.</p> }
      @if (error()) { <p class="note warn" role="alert">{{ error() }}</p> }
    </section>
  } @else {
    <div class="two">
      <section class="panel">
        <h2>Sign in</h2>
        <form class="form" (submit)="$event.preventDefault(); signIn()">
          <label>E-mail <input type="email" autocomplete="username" [value]="email()" (input)="email.set($any($event.target).value)" required /></label>
          <label>Password <input type="password" autocomplete="current-password" [value]="password()" (input)="password.set($any($event.target).value)" required /></label>
          <button class="btn" type="submit" [disabled]="busy()">Sign in</button>
        </form>
      </section>
      <section class="panel">
        <h2>Create account</h2>
        <form class="form" (submit)="$event.preventDefault(); signUp()">
          <label>Name <input type="text" autocomplete="name" [value]="name()" (input)="name.set($any($event.target).value)" required /></label>
          <label>E-mail <input type="email" autocomplete="email" [value]="email()" (input)="email.set($any($event.target).value)" required /></label>
          <label>Password (8+ characters) <input type="password" autocomplete="new-password" minlength="8" [value]="password()" (input)="password.set($any($event.target).value)" required /></label>
          <button class="btn" type="submit" [disabled]="busy()">Create account</button>
        </form>
      </section>
    </div>
    @if (error()) { <p class="note warn" role="alert">{{ error() }}</p> }
  }
  `,
})
export class AccountComponent {
  protected api = inject(ApiService);
  protected data = inject(DataService);

  protected email = signal('');
  protected name = signal('');
  protected password = signal('');
  protected busy = signal(false);
  protected error = signal('');
  protected history = signal<Submission[]>([]);
  protected loaded = signal(false);

  protected async signIn() { await this.guard(() => this.api.login(this.email(), this.password())); }
  protected async signUp() { await this.guard(() => this.api.register(this.email(), this.name(), this.password())); }
  protected async signOut() { await this.api.logout(); this.history.set([]); this.loaded.set(false); this.password.set(''); }

  protected loadHistory() {
    this.api.submissions().subscribe({
      next: (r) => { this.history.set(r.items); this.loaded.set(true); this.error.set(''); },
      error: (e) => this.error.set(apiErrorText(e)),
    });
  }

  protected pair(s: Submission, key: string): string {
    const m = s.result.models[key];
    if (!m) return '–';
    const p = (v: number) => `${(v * 100).toFixed(1)}%`;
    return `${p(m.intact.probability_signal)} → ${p(m.degraded.probability_signal)}`;
  }

  private async guard(fn: () => Promise<void>) {
    this.busy.set(true); this.error.set('');
    try { await fn(); this.password.set(''); if (this.api.user()) this.loadHistory(); }
    catch (e) { this.error.set(apiErrorText(e as never)); }
    finally { this.busy.set(false); }
  }
}
