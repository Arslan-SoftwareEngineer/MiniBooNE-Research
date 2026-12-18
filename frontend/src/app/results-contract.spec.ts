/**
 * Contract between the Python trainer and everything that reads its output.
 * ml-service/train.py writes these two files; the Study tab and the paper tooling consume them.
 * (A previous train.py silently produced a different schema, which broke the Study tab.)
 */
import results from '../../public/results.json';
import info from '../../public/model_info.json';
import { MODEL_STYLE, ModelInfo, Results } from './models';

const r = results as unknown as Results;
const m = info as unknown as ModelInfo;

describe('public/results.json', () => {
  it('carries every field the Study tab reads', () => {
    for (const k of ['model_id', 'n_rows', 'n_features', 'n_train', 'n_test', 'split', 'replication', 'dropout', 'noise', 'top_features', 'bottom_features']) {
      expect(r).toHaveProperty(k);
    }
    expect(r.n_train + r.n_test).toBe(r.n_rows);
  });

  it('has a display style for every model series', () => {
    const names = [...Object.keys(r.dropout.series), ...Object.keys(r.noise.groups['top'].series)];
    for (const n of names) expect(MODEL_STYLE).toHaveProperty(n);
  });

  it('keeps arrays aligned with their x axes', () => {
    for (const s of Object.values(r.dropout.series)) {
      expect(s.mean).toHaveLength(r.dropout.rates.length);
      expect(s.std).toHaveLength(r.dropout.rates.length);
    }
    for (const g of Object.values(r.noise.groups)) {
      for (const s of Object.values(g.series)) expect(s.mean).toHaveLength(r.noise.alphas.length);
      expect(Object.keys(g.collapse_alpha).sort()).toEqual(Object.keys(g.series).sort());
    }
    expect(r.dropout.rates[0]).toBe(0);
  });

  it('reports accuracies as probabilities', () => {
    for (const row of r.replication) {
      expect(row.accuracy).toBeGreaterThan(0.5);
      expect(row.accuracy).toBeLessThanOrEqual(1);
    }
  });
});

describe('public/model_info.json', () => {
  it('matches the results file and lists the sensors and example events', () => {
    expect(m.model_id).toBe(r.model_id);
    expect(m.features).toHaveLength(r.n_features);
    expect(m.samples.length).toBeGreaterThan(0);
    expect(m.samples[0].values).toHaveLength(r.n_features);
  });
});
