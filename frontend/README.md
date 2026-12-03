# CardioLLM frontend

Web interface for CardioLLM, built with Next.js (App Router), React and TypeScript. It talks to the FastAPI server in `../src/cardiollm/api/`.

## Run it

Requires Node.js 20 or newer (`node -v`). Start the API first, from the project root:

```bash
python -m cardiollm.api
```

Then, in a second terminal:

```bash
cd frontend
npm install        # first time only
npm run dev        # development, with hot reload
```

Open http://localhost:3000.

For a faster production version: `npm run build`, then `npm start`. If the API is not on `http://127.0.0.1:8000`, create a file `frontend/.env.local` containing `NEXT_PUBLIC_API_URL=http://your-host:8000`, then restart `npm run dev`.

## What is on screen

| Area | What it does |
|---|---|
| Landing page (`/`) | Fixed navbar (Home, About, Open the chat) that marks the section on screen. Home: the artwork, the pitch and "Start a conversation" (opens `/chat`). About: how a question is answered, results on held-out data, the open datasets, and what the app is not. Its own type: Big Shoulders (condensed signage face) for headlines, Atkinson Hyperlegible Next (Braille Institute) for text. |
| Top bar | Shows which models the API has loaded (`GET /health`); turns red with the start command when the API is not reachable. The left panel button shows or hides the conversation list, the right one the patient sheet. Both panels can be resized by dragging their inner edge (or with the arrow keys; double click resets), and the layout is remembered in the browser. |
| Conversation list (left) | "New chat" at the top starts a new conversation. Below it, every saved conversation, grouped by Today, Yesterday, Previous 7 days and Older (`GET /threads`). Click one to reopen it exactly as it was, with its ECG strip, findings and sources (`GET /threads/{id}`). The bin icon asks for confirmation before deleting (`DELETE /threads/{id}`). On narrow screens it becomes a drawer. |
| Welcome | Three starter questions, and one-click sample ECGs (`GET /samples`, files exported by notebook 01). |
| Conversation | Chat layout: your messages on the right in rose bubbles (Familjen Grotesk), CardioLLM on the left on white cards in Newsreader (serif), like a written clinical note. Citations `[1]` become chips that open the matching source. Emergencies render as a red alert; safety notes as amber callouts. |
| Waiting state | A heart monitor trace sweeps while the model works, with elapsed seconds, because answers take 30 to 90 s on a CPU. |
| Composer | Text, an ECG file (`.npy` or `.csv`, sampling rate detected from the length and editable), and vitals. Enter sends, Shift+Enter adds a line. |
| Vitals dialog | The fields of `PatientVitals` (age, sex, height, weight, blood pressure, cholesterol, glucose, smoking, alcohol, activity), validated with the same ranges as the API. |
| Patient sheet | The uploaded ECG drawn to scale on ECG paper (25 mm/s, 10 mm/mV, two 5 s rows, any of the 12 leads), the 6 finding probabilities with flagged ones highlighted, the risk profile with its factors, and the sources of the last answer. On phones it becomes a drawer. |

## Design

The interface borrows the visual language of a hospital ECG printout: rose paper, a red millimetre grid and navy ink. Oxblood marks the brand and flagged findings; bright red is reserved for emergencies. Typefaces are self-hosted through Fontsource, so nothing loads from Google at runtime:

- **Familjen Grotesk** for the interface and the user's messages
- **Newsreader** (with optical sizes) for the assistant's answers and headings

All colours and type settings are CSS variables at the top of `app/globals.css`.

## Code map

```
app/
  layout.tsx        fonts and global styles
  page.tsx          renders <CardioApp />
  globals.css       the whole design system (tokens, layout, components, responsive rules)
  icon.svg          favicon
components/
  (app/page.tsx      landing page; app/landing.css its styles; components/LandingNav.tsx its navbar; app/chat/page.tsx the chat route)
  CardioApp.tsx     state, layout, sending messages, opening saved conversations, composer, welcome screen
  History.tsx       conversation list (left sidebar): new chat, reopen, delete with confirmation
  Resizer.tsx       drag handle that resizes the two side panels
  Turn.tsx          one message: markdown answer, citations, emergency, safety notes, errors
  PatientSheet.tsx  right panel: ECG strip, findings, risk, sources
  EcgStrip.tsx      draws the ECG to scale on ECG paper (SVG, units are millimetres)
  MonitorLoader.tsx waiting animation and the heartbeat glyph
  VitalsDialog.tsx  vitals form (native <dialog>)
lib/
  api.ts            typed client for the API
  ecg.ts            reads .npy and .csv ECG files in the browser
  labels.ts         plain-language names of the 6 ECG labels
```

## Accessibility

Keyboard reachable everywhere with visible focus rings, native `<dialog>` for the vitals form, live regions for new answers and the waiting state, labelled icon buttons, and `prefers-reduced-motion` turns the animations off.
