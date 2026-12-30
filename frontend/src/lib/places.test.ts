import { describe, expect, it } from 'vitest';
import { sortPlaces } from '../components/Library';

describe('sortPlaces', () => {
  it('puts the home folders first and mounted or system locations last', () => {
    expect(sortPlaces(['/mnt/c', '/srv/data', '/opt/app', '/home/ayse', '/data', 'C:\\Users\\ayse', '/media/usb'])).toEqual([
      '/home/ayse', 'C:\\Users\\ayse', '/data', '/mnt/c', '/srv/data', '/opt/app', '/media/usb',
    ]);
  });
});
