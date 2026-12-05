import { defineConfig } from 'vite';

// Backend adresi: varsayılan localhost. Başka makinedeki sunucu için:
//   API_URL=http://192.168.1.20:8000 npm run dev
const api = process.env.API_URL || 'http://localhost:8000';

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      '/api': api,
      '/outputs': api,
      '/shared': api,
    },
    fs: { allow: ['.', '../shared'] }, // yalnız shared/ (nose_tools.json)
  },
});
