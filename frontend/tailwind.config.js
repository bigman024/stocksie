/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        accent: '#3b82f6',
        green: '#22c55e',
        red: '#ef4444',
        dim: '#64748b',
      },
    },
  },
  plugins: [],
}
