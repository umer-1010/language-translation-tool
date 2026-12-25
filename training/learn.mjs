// Feed sentences.txt to the translation models and save every answer.
// Usage (inside training/): npm install @huggingface/transformers@3.8.1 && node learn.mjs
import { pipeline } from '@huggingface/transformers';
import fs from 'node:fs';

const OPUS = 'Xenova/opus-mt-';
const MODELS = {
  Urdu: ['client-onnx-hub/opus-mt-en-inc', '>>urd<< '],
  Hindi: [OPUS + 'en-hi'], Arabic: [OPUS + 'en-ar'], German: [OPUS + 'en-de'],
  French: [OPUS + 'en-fr'], Spanish: [OPUS + 'en-es'], Italian: [OPUS + 'en-it'],
  Portuguese: [OPUS + 'en-ROMANCE', '>>pt<< '], Dutch: [OPUS + 'en-nl'],
  Russian: [OPUS + 'en-ru'], Turkish: [OPUS + 'en-mul', '>>tur<< '],
  Chinese: [OPUS + 'en-zh'],
};
const sentences = fs.readFileSync('sentences.txt', 'utf8').trim().split('\n');
const answers = fs.existsSync('answers.json') ? JSON.parse(fs.readFileSync('answers.json')) : {};

for (const [language, [model, prefix = '']] of Object.entries(MODELS)) {
  if (answers[language]?.length === sentences.length) continue;
  const translate = await pipeline('translation', model, { dtype: 'q8' });
  answers[language] = [];
  for (const sentence of sentences) {
    const [output] = await translate(prefix + sentence, { max_new_tokens: 60, num_beams: 4 });
    answers[language].push(output.translation_text.trim());
  }
  fs.writeFileSync('answers.json', JSON.stringify(answers));
  console.log(language, 'done', new Date().toISOString());
  await translate.dispose();
}

// Keep the usable answers as scd/memory.txt, in the columns of phrases.txt.
const COLUMNS = ['Urdu', 'Hindi', 'Arabic', 'German', 'French', 'Spanish', 'Italian',
  'Portuguese', 'Dutch', 'Russian', 'Turkish', 'Chinese', 'Japanese'];
const NO_LATIN = ['Urdu', 'Hindi', 'Arabic', 'Russian', 'Chinese'];

function usable(answer = '', sentence, language) {
  const broken = /[|/⁇]|<unk>|(\S+)( \1){2}/.test(answer);
  const foreign = NO_LATIN.includes(language) && /[a-z]/i.test(answer);
  return broken || foreign || answer.length > 3 * sentence.length ? '' : answer;
}

const rows = sentences.map((sentence, i) =>
  [sentence, ...COLUMNS.map((name) => usable(answers[name]?.[i], sentence, name))].join('|'));
fs.writeFileSync('../scd/memory.txt', [
  '# Sentences with the answers of the translation models (made by training/learn.mjs).',
  '# Used only for a draft while a model is still loading. Same columns as phrases.txt.',
  '[memory]', ...rows, ''].join('\n'));
