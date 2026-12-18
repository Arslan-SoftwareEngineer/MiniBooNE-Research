import { Injectable, inject, signal } from '@angular/core';
import { HttpClient, HttpHeaders } from '@angular/common/http';
import { Observable, firstValueFrom } from 'rxjs';
import { DataService } from './data.service';
import { CompareResponse } from './models';

export interface User { id: number; email: string; name: string; }
export interface EventSummary {
  id: string; label: string; y: number; description: string; preview: Record<string, number>;
}
export interface EventDetail {
  id: string; label: string; y: number; description: string; features: Record<string, number>;
}
export interface EventPage { items: EventSummary[]; total: number; limit: number; offset: number; }
export interface Submission {
  id: number; event_id: string | null; offline: string[]; created_at: string; result: CompareResponse;
}
interface LoginResponse { token: string; expires_at: number; user: User; }

const TOKEN_KEY = 'miniboone.token';

function readToken(): string | null {
  try { return sessionStorage.getItem(TOKEN_KEY); } catch { return null; }
}
function writeToken(token: string | null): void {
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token); else sessionStorage.removeItem(TOKEN_KEY);
  } catch { /* storage can be unavailable (private mode); the session then lasts for this page only */ }
}

/** Human-readable text for an error returned by the PHP API (including field-level validation). */
export function apiErrorText(e: { status?: number; error?: { error?: string; fields?: Record<string, string> }; message?: string }): string {
  const fields = e.error?.fields ? Object.values(e.error.fields).join(' ') : '';
  const base = e.error?.error || e.message || 'request failed';
  return `${base}${fields ? ' ' + fields : ''}`.trim();
}

/** Calls the PHP REST API (users, catalogue, stored submissions). */
@Injectable({ providedIn: 'root' })
export class ApiService {
  private http = inject(HttpClient);
  private data = inject(DataService);

  readonly user = signal<User | null>(null);
  private token = signal<string | null>(readToken());

  private url(path: string): string { return `${this.data.config().apiBase}${path}`; }
  private opts() {
    const t = this.token();
    return t ? { headers: new HttpHeaders({ Authorization: `Bearer ${t}` }) } : {};
  }

  /** Re-validate a token kept from an earlier page load. */
  async restore(): Promise<void> {
    if (!this.token() || !this.data.config().apiBase) return;
    try {
      const r = await firstValueFrom(this.http.get<{ user: User }>(this.url('/auth/me'), this.opts()));
      this.user.set(r.user);
    } catch {
      this.token.set(null); writeToken(null); this.user.set(null);
    }
  }

  async register(email: string, name: string, password: string): Promise<void> {
    await firstValueFrom(this.http.post(this.url('/auth/register'), { email, name, password }));
    await this.login(email, password);
  }

  async login(email: string, password: string): Promise<void> {
    const r = await firstValueFrom(this.http.post<LoginResponse>(this.url('/auth/login'), { email, password }));
    this.token.set(r.token); writeToken(r.token); this.user.set(r.user);
  }

  async logout(): Promise<void> {
    try { await firstValueFrom(this.http.post(this.url('/auth/logout'), {}, this.opts())); } catch { /* already invalid */ }
    this.token.set(null); writeToken(null); this.user.set(null);
  }

  events(label: string, limit: number, offset: number): Observable<EventPage> {
    const q = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (label) q.set('label', label);
    return this.http.get<EventPage>(this.url(`/events?${q.toString()}`));
  }

  event(id: string): Observable<{ event: EventDetail }> {
    return this.http.get<{ event: EventDetail }>(this.url(`/events/${encodeURIComponent(id)}`));
  }

  compareEvent(eventId: string, offline: string[]): Observable<CompareResponse> {
    return this.http.post<CompareResponse>(this.url('/compare'), { event_id: eventId, offline });
  }

  submit(eventId: string, offline: string[]): Observable<{ id: number; result: CompareResponse }> {
    return this.http.post<{ id: number; result: CompareResponse }>(
      this.url('/submissions'), { event_id: eventId, offline }, this.opts());
  }

  submissions(): Observable<{ items: Submission[]; total: number }> {
    return this.http.get<{ items: Submission[]; total: number }>(this.url('/submissions'), this.opts());
  }
}
