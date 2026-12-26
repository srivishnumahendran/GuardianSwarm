import { act, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { ConfigTable } from '../pages/Analytics';
import { pickAction } from '../lab/Playground';
import { Rng } from '../lab/commons';
import type { RunSummary } from '../lib/types';
import { NotFound } from '../app';
import { LineChart } from './LineChart';
import { OutcomeBar } from './OutcomeBar';
import { Boundary, Load, SourceTag, Tabs } from './ui';

beforeAll(() => { vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} }); });
const series = [{ name: 'IPPO', color: 'red', x: [0, 10, 20], y: [1, null, 3] }, { name: 'MAPPO', color: 'blue', x: [0, 10, 20], y: [2, 2, 2] }];

describe('LineChart', () => {
  it('names itself, shows a legend, and breaks the line where a value is missing', () => {
    const { container } = render(<LineChart title="Return" series={series} xLabel="Steps" />);
    expect(screen.getByRole('img', { name: /^Return\. IPPO, MAPPO against Steps/ })).toBeVisible();
    const first = [...container.querySelectorAll('path[stroke="red"]')].map((p) => p.getAttribute('d')!)[0];
    expect(first.match(/M/g)).toHaveLength(2); expect(first).not.toContain('NaN');
  });
  it('offers the same data as a table', async () => {
    render(<LineChart title="Return" series={series} xLabel="Steps" />);
    await userEvent.click(screen.getByRole('button', { name: 'Show Return as a table' }));
    expect(within(screen.getByRole('table')).getAllByRole('row')).toHaveLength(4);
  });
  it('moves a linked clock with the arrow keys', async () => {
    const seek = vi.fn();
    render(<LineChart title="Return" series={series} xLabel="Steps" cursor={10} onSeek={seek} />);
    screen.getByRole('img', { name: /Return/ }).focus();
    await userEvent.keyboard('{ArrowRight}');
    expect(seek).toHaveBeenCalledWith(10.4);
  });
  it('survives an empty selection', () => { render(<LineChart title="Nothing" series={[]} xLabel="Steps" />); expect(screen.getByRole('img', { name: /Nothing/ })).toBeVisible(); });
});

it('OutcomeBar states its shares in words', () => { render(<OutcomeBar values={[0.5, 0.25, 0.25, 0]} />); expect(screen.getByRole('img').getAttribute('aria-label')).toMatch(/50%/); });

it('SourceTag names all three kinds of evidence', () => {
  render(<><SourceTag kind="recorded" /><SourceTag kind="simulated" /><SourceTag kind="illustrative" /></>);
  for (const t of ['Recorded', 'Simulated', 'Illustrative']) expect(screen.getByText(t)).toBeVisible();
});

it('Load shows loading, then an error with a working retry, then content', async () => {
  const retry = vi.fn();
  const { rerender } = render(<Load from={{ retry }}>{(x) => <p>{String(x)}</p>}</Load>);
  expect(screen.getByRole('status')).toBeInTheDocument();
  rerender(<Load from={{ retry, error: 'The server could not be reached.' }}>{(x) => <p>{String(x)}</p>}</Load>);
  expect(screen.getByRole('alert')).toHaveTextContent('could not be reached');
  await userEvent.click(screen.getByRole('button', { name: /try again/i })); expect(retry).toHaveBeenCalledOnce();
  rerender(<Load from={{ retry, data: 'ready' }}>{(x) => <p>{String(x)}</p>}</Load>);
  expect(screen.getByText('ready')).toBeVisible();
});

it('Boundary replaces a crashed page with a message', () => {
  const quiet = vi.spyOn(console, 'error').mockImplementation(() => {});
  const Bad = () => { throw new Error('secret detail'); };
  render(<Boundary><Bad /></Boundary>);
  expect(screen.getByRole('alert')).toBeVisible(); expect(document.body).not.toHaveTextContent('secret detail');
  quiet.mockRestore();
});

it('Tabs report the chosen option', async () => {
  const change = vi.fn();
  render(<Tabs label="View" value="a" onChange={change} options={[['a', 'One'], ['b', 'Two']]} />);
  await userEvent.click(screen.getByText('Two')); expect(change).toHaveBeenCalledWith('b');
});

it('ConfigTable filters settings and isolates differences', async () => {
  const run = (id: string, gamma: number) => ({ summary: { id } as RunSummary, config: { env: { weather: 'random' }, train: { gamma } } });
  render(<ConfigTable runs={[run('a', 0.9), run('b', 0.99)]} name={(s) => s.id} />);
  expect(screen.getByText('env.weather')).toBeVisible();
  await userEvent.click(screen.getByLabelText('Only differences'));
  expect(screen.queryByText('env.weather')).toBeNull(); expect(screen.getByText('train.gamma')).toBeVisible();
  await userEvent.type(screen.getByLabelText('Filter settings'), 'zzz');
  expect(screen.getByText('No setting matches.')).toBeVisible();
});

it('sampling follows the policy’s probabilities; likeliest never varies', () => {
  const rng = new Rng(1), counts = [0, 0, 0, 0, 0];
  for (let i = 0; i < 4000; i++) counts[pickAction([0, Math.log(3), -50, -50, -50], 'sampled', rng)]++;
  expect(counts[1] / 4000).toBeCloseTo(0.75, 1); expect(counts[2] + counts[3] + counts[4]).toBe(0);
  expect(pickAction([0, 1, 0, 0, 0], 'argmax', rng)).toBe(1);
});

it('NotFound leads back to the overview', async () => {
  await act(async () => { render(<MemoryRouter><NotFound /></MemoryRouter>); });
  expect(screen.getByRole('link', { name: /overview/i })).toHaveAttribute('href', '/');
});
