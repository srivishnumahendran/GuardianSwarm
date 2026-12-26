import { MAX_EPISODES, QLearner, type Settings } from './qlearn';

// Runs off the main thread; the page can terminate it at any time.
self.onmessage = (e: MessageEvent<Settings>) => {
  const settings = { ...e.data, episodes: Math.min(e.data.episodes, MAX_EPISODES) };
  const learner = new QLearner(settings);
  const every = Math.max(1, Math.round(settings.episodes / 40));
  self.postMessage({ progress: learner.evaluate() });
  while (learner.episode < settings.episodes) {
    learner.trainEpisode();
    if (learner.episode % every === 0) self.postMessage({ progress: learner.evaluate(), q: learner.q.slice() });
  }
  self.postMessage({ done: true, q: learner.q.slice() });
};
