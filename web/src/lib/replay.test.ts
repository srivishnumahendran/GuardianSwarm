import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { nearestIndex, smooth } from '../components/LineChart';
import { useClock } from './clock';
import { byPolicy, compact, duration, policyName, shortPolicy } from './format';
import { aliveAt, endOf, locate, markers, position, speed, telemetryCsv } from './replay';
import { demoReplay } from './replay.fixture';

const r = demoReplay();
describe('replay frames', () => {
  it('finds the frame at or before a time, and the fraction to the next', () => {
    expect(locate(r, 0)[0]).toBe(0);
    expect(locate(r, 6 * 0.05)[0]).toBe(3); // 0.3 / 0.05 is just under 6 in floating point
    const [f, k] = locate(r, 0.15);
    expect(f).toBe(1); expect(k).toBeCloseTo(0.5);
    expect(locate(r, 99)).toEqual([4, 0]);
  });
  it('handles a last frame that is closer than the usual stride', () => {
    const [f, k] = locate(r, 0.325); // frames at 0.3 s and 0.35 s
    expect(f).toBe(3); expect(k).toBeCloseTo(0.5);
  });
  it('interpolates active agents and never moves one that has stopped', () => {
    expect(position(r, 3, 0, 0.5)[0]).toBeCloseTo(0.5);
    expect(aliveAt(r, 1, 0)).toBe(true); expect(aliveAt(r, 2, 0)).toBe(false);
    expect(position(r, 0, 1, 0.9)).toEqual(position(r, 0, 1));
  });
  it('converts centimetres to metres', () => { expect(position(r, 3, 1)[0]).toBe(1); expect(speed(r, 3, 0)).toBeCloseTo(10); });
  it('names events with their agent and site', () => {
    expect(markers(r, ['power_plant']).map((m) => m.label)).toEqual(['Interception, Intruder 1', 'Breach, Intruder 2 reached power plant', 'Flight failure, Defender 1: out of bounds']);
  });
  it('exports every frame to CSV with a full header', () => {
    const lines = telemetryCsv(r).trim().split('\n');
    expect(lines).toHaveLength(6);
    expect(new Set(lines.map((l) => l.split(',').length))).toEqual(new Set([1 + 6 * 7 + 1]));
    expect(lines[0]).toContain('D1_x'); expect(lines[5].startsWith('0.35,')).toBe(true);
  });
});

describe('playback clock', () => {
  beforeEach(() => { vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'] }); });
  afterEach(() => { vi.useRealTimers(); });
  it('clamps seeking, plays at the chosen speed, and stops at the end', () => {
    const { result: c } = renderHook(() => useClock(endOf(r) * 10));
    act(() => c.current.seek(-5)); expect(c.current.t).toBe(0);
    act(() => c.current.seek(999)); expect(c.current.t).toBeCloseTo(3.5);
    act(() => { c.current.seek(0); c.current.setSpeed(1); }); act(() => c.current.toggle());
    act(() => { vi.advanceTimersByTime(1000); });
    expect(c.current.ref.current).toBeGreaterThan(0.9); expect(c.current.ref.current).toBeLessThan(1.1);
    act(() => { vi.advanceTimersByTime(5000); });
    expect(c.current.playing).toBe(false); expect(c.current.t).toBeCloseTo(3.5);
    act(() => c.current.toggle()); expect(c.current.t).toBe(0); // playing again restarts
  });
});

describe('chart and format helpers', () => {
  it('finds the nearest index', () => { expect([-1, 0, 4, 6, 99].map((v) => nearestIndex([0, 5, 10], v))).toEqual([0, 0, 1, 1, 2]); });
  it('smooths without inventing values where none were logged', () => {
    const out = smooth([1, null, 3, 5], 3);
    expect(out[1] === null || Number.isFinite(out[1])).toBe(true);
    expect(smooth([1, null, 3], 1)).toEqual([1, null, 3]);
    expect(smooth([null, null], 3)).toEqual([null, null]);
  });
  it('formats numbers, durations and policy names', () => {
    expect([compact(250000), compact(1.5e6), compact(0), compact(0.00001)]).toEqual(['250K', '1.5M', '0', '1.0e-5']);
    expect([duration(9.96), duration(65), duration(9380)]).toEqual(['10.0 s', '1 min 5 s', '2 h 36 min']);
    expect(policyName('mappo_v3_shared_team_v4_dagger_12k_best')).toBe('MAPPO v3, warm start, 12k');
    expect(shortPolicy('pursuit')).toBe('Pursuit');
    expect(['hover', 'mansac_v1_x', 'ippo_v2_x'].sort(byPolicy)).toEqual(['ippo_v2_x', 'mansac_v1_x', 'hover']);
  });
});
