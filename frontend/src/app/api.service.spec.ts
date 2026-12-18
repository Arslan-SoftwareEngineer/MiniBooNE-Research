import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ApiService, apiErrorText } from './api.service';
import { DataService } from './data.service';

const TOKEN = 't'.repeat(64);

describe('ApiService', () => {
  let api: ApiService;
  let http: HttpTestingController;

  beforeEach(() => {
    sessionStorage.clear();
    TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] });
    TestBed.inject(DataService).config.set({ apiBase: '/api' });
    api = TestBed.inject(ApiService);
    http = TestBed.inject(HttpTestingController);
  });
  afterEach(() => http.verify());

  async function signIn() {
    const done = api.login('a@b.co', 'password1');
    const req = http.expectOne('/api/auth/login');
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ email: 'a@b.co', password: 'password1' });
    req.flush({ token: TOKEN, expires_at: 1, user: { id: 1, email: 'a@b.co', name: 'A' } });
    await done;
  }

  it('logs in and sends the token as a bearer header on protected calls', async () => {
    await signIn();
    expect(api.user()?.name).toBe('A');

    api.submissions().subscribe();
    const req = http.expectOne('/api/submissions');
    expect(req.request.headers.get('Authorization')).toBe(`Bearer ${TOKEN}`);
    req.flush({ items: [], total: 0 });
  });

  it('forgets the user on logout even if the server call fails', async () => {
    await signIn();
    const done = api.logout();
    http.expectOne('/api/auth/logout').flush({ error: 'x' }, { status: 401, statusText: 'Unauthorized' });
    await done;
    expect(api.user()).toBeNull();
  });

  it('builds catalogue queries with paging and label filter', () => {
    api.events('signal', 8, 16).subscribe();
    http.expectOne('/api/events?limit=8&offset=16&label=signal').flush({ items: [], total: 0, limit: 8, offset: 16 });
  });

  it('posts the event id and offline sensors to /compare', () => {
    api.compareEvent('evt-001', ['ParticleID_0']).subscribe();
    const req = http.expectOne('/api/compare');
    expect(req.request.body).toEqual({ event_id: 'evt-001', offline: ['ParticleID_0'] });
    req.flush({});
  });
});

describe('apiErrorText', () => {
  it('joins the message and field errors', () => {
    expect(apiErrorText({ error: { error: 'Validation failed.', fields: { email: 'Enter a valid e-mail address.' } } }))
      .toBe('Validation failed. Enter a valid e-mail address.');
  });
  it('falls back to the transport message', () => {
    expect(apiErrorText({ message: 'Http failure' })).toBe('Http failure');
  });
});
