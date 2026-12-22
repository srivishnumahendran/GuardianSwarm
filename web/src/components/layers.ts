export type View = 'perspective' | 'top' | 'follow';
export interface Layers { trails: boolean; labels: boolean; sensors: boolean; roads: boolean; events: boolean }
export const LAYERS: Layers = { trails: true, labels: true, sensors: false, roads: true, events: true };
