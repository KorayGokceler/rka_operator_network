import '@testing-library/jest-dom/vitest';

// the tests assert Turkish texts unless they switch the language themselves (jsdom reports an English browser)
window.localStorage.setItem('crest.lang', 'tr');
