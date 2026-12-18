import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { ApiService, EventDetail, EventSummary, apiErrorText } from './api.service';
import { DataService } from './data.service';
import { CompareResponse } from './models';

type Scenario = 'none' | 'r10' | 'r20' | 'r30' | 'r40' | 'top5';

const PAGE = 8;

@Component({
  selector: 'app-catalog',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
  <section class="panel">
    <div class="panel-head">
      <h2>Event catalogue</h2>
      <label class="inline">Show
        <select (change)="setLabel($any($event.target).value)">
          <option value="">all events</option>
          <option value="signal">signal</option>
          <option value="background">background</option>
        </select>
      </label>
    </div>
    <p class="lede">Held-out MiniBooNE events served by the PHP API. Open one, switch sensors off, and compare the baseline with the dropout-trained model.</p>

    @if (apiOff()) {
      <p class="note warn" role="alert">The PHP API is not reachable, so the catalogue cannot load. Start the stack with <code>docker compose up -d --build</code>.</p>
    } @else {
      <table class="tbl">
        <thead><tr><th>Event</th><th>Class</th><th>Description</th><th></th></tr></thead>
        <tbody>
          @for (e of items(); track e.id) {
            <tr [class.sel]="selected()?.id === e.id">
              <td><code>{{ e.id }}</code></td><td>{{ e.label }}</td><td>{{ e.description }}</td>
              <td class="num"><button type="button" class="btn ghost" (click)="open(e)">Open</button></td>
            </tr>
          } @empty { <tr><td colspan="4">No events.</td></tr> }
        </tbody>
      </table>
      <div class="actions">
        <button type="button" class="btn ghost" (click)="page(-1)" [disabled]="offset() === 0">Previous</button>
        <span class="count">{{ offset() + 1 }}–{{ Math.min(offset() + items().length, total()) }} of {{ total() }}</span>
        <button type="button" class="btn ghost" (click)="page(1)" [disabled]="offset() + PAGE >= total()">Next</button>
      </div>
      @if (error()) { <p class="note warn" role="alert">{{ error() }}</p> }
    }
  </section>

  @if (selected(); as ev) {
    <section class="panel">
      <h2>{{ ev.id }} · {{ ev.label }}</h2>
      <p class="lede">{{ ev.description }} It has {{ names().length }} sensor readings (first three: {{ firstThree() }}).</p>
      <div class="actions">
        <label class="inline">Sensors switched off
          <select (change)="scenario.set($any($event.target).value)">
            <option value="none">none</option>
            <option value="r10">10% at random</option>
            <option value="r20">20% at random</option>
            <option value="r30">30% at random</option>
            <option value="r40">40% at random</option>
            <option value="top5">the 5 most important</option>
          </select>
        </label>
        <button type="button" class="btn" (click)="run(false)" [disabled]="busy()">Compare models</button>
        @if (api.user()) {
          <button type="button" class="btn ghost" (click)="run(true)" [disabled]="busy()">Compare and save result</button>
        } @else {
          <span class="dim">Sign in (Account tab) to save results.</span>
        }
      </div>

      @if (result(); as r) {
        <table class="tbl" aria-label="Model comparison">
          <thead><tr><th>Model</th><th class="num">P(signal), all sensors</th><th class="num">P(signal), {{ r.n_offline }} off</th><th>Answer</th></tr></thead>
          <tbody>
            @for (row of rows(); track row.key) {
              <tr><td>{{ row.label }}</td><td class="num">{{ row.intact }}</td><td class="num">{{ row.degraded }}</td><td>{{ row.changed ? 'changed' : 'held' }}</td></tr>
            }
          </tbody>
        </table>
        @if (savedId()) { <p class="finding">Saved as submission #{{ savedId() }}.</p> }
      }
    </section>
  }
  `,
})
export class CatalogComponent {
  protected api = inject(ApiService);
  private data = inject(DataService);
  protected readonly PAGE = PAGE;
  protected readonly Math = Math;

  protected items = signal<EventSummary[]>([]);
  protected total = signal(0);
  protected offset = signal(0);
  protected label = signal('');
  protected selected = signal<EventDetail | null>(null);
  protected scenario = signal<Scenario>('none');
  protected result = signal<CompareResponse | null>(null);
  protected savedId = signal<number | null>(null);
  protected busy = signal(false);
  protected error = signal('');
  protected apiOff = computed(() => this.data.apiState() === 'static' || this.data.apiState() === 'offline');

  protected names = computed(() => Object.keys(this.selected()?.features ?? {}));
  protected firstThree = computed(() =>
    Object.entries(this.selected()?.features ?? {}).slice(0, 3).map(([k, v]) => `${k}=${v}`).join(', '));
  protected rows = computed(() => {
    const r = this.result();
    if (!r) return [];
    const labels: Record<string, string> = { baseline: 'XGBoost baseline', robust: 'XGBoost, dropout-trained', mlp: 'MLP' };
    return Object.entries(r.models).map(([key, m]) => ({
      key, label: labels[key] ?? key,
      intact: `${(m.intact.probability_signal * 100).toFixed(1)}%`,
      degraded: `${(m.degraded.probability_signal * 100).toFixed(1)}%`,
      changed: m.intact.prediction !== m.degraded.prediction,
    }));
  });

  constructor() { this.load(); }

  protected setLabel(v: string) { this.label.set(v); this.offset.set(0); this.load(); }
  protected page(dir: number) { this.offset.update((o) => Math.max(0, o + dir * PAGE)); this.load(); }

  private load() {
    if (this.apiOff()) return;
    this.api.events(this.label(), PAGE, this.offset()).subscribe({
      next: (p) => { this.items.set(p.items); this.total.set(p.total); this.error.set(''); },
      error: (e) => this.error.set(apiErrorText(e)),
    });
  }

  protected open(e: EventSummary) {
    this.api.event(e.id).subscribe({
      next: (r) => { this.selected.set(r.event); this.result.set(null); this.savedId.set(null); this.error.set(''); },
      error: (err) => this.error.set(apiErrorText(err)),
    });
  }

  /** Sensor names to switch off for the chosen scenario. */
  private offlineNames(): string[] {
    const names = this.names();
    const sc = this.scenario();
    if (sc === 'none') return [];
    if (sc === 'top5') {
      return (this.data.info()?.features ?? []).filter((f) => f.rank <= 5).map((f) => f.name).filter((n) => names.includes(n));
    }
    const k = Math.max(1, Math.round((Number(sc.slice(1)) / 100) * names.length));
    const shuffled = [...names];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    return shuffled.slice(0, k);
  }

  protected run(save: boolean) {
    const ev = this.selected();
    if (!ev) return;
    this.busy.set(true); this.savedId.set(null);
    const offline = this.offlineNames();
    const done = () => this.busy.set(false);
    if (save) {
      this.api.submit(ev.id, offline).subscribe({
        next: (r) => { this.result.set(r.result); this.savedId.set(r.id); this.error.set(''); done(); },
        error: (e) => { this.error.set(apiErrorText(e)); done(); },
      });
    } else {
      this.api.compareEvent(ev.id, offline).subscribe({
        next: (r) => { this.result.set(r); this.error.set(''); done(); },
        error: (e) => { this.error.set(apiErrorText(e)); done(); },
      });
    }
  }
}
