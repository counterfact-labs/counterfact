import { error } from 'node:console';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

function withoutComments(text: string): string {
  return text.replace(/<!--[\s\S]*?(?:-->|$)/g, '');
}

function sections(markdown: string): { title: string; text: string }[] {
  const result: { title: string; text: string }[] = [];
  let fence = '';
  let current: { title: string; text: string } | undefined;
  for (const line of withoutComments(markdown).split(/\r?\n/)) {
    const marker = line.match(/^ {0,3}(`{3,}|~{3,})/);
    if (marker) {
      if (!fence) fence = marker[1];
      else if (marker[1][0] === fence[0] && marker[1].length >= fence.length) fence = '';
    } else if (!fence) {
      const heading = line.match(/^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
      if (heading && heading[1].length <= 2) {
        current = heading[1].length === 2 ? { title: heading[2], text: '' } : undefined;
        if (current) result.push(current);
        continue;
      }
    }
    if (current) current.text += line + '\n';
  }
  return result;
}

// Formatting and empty checklist markers do not count as an answer.
function words(text: string): string {
  return withoutComments(text)
    .replace(/^ {0,3}(?:`{3,}|~{3,}).*$/gm, '')
    .replace(/^\s*[-*+]\s+\[[ xX]\]\s*/gm, '')
    .replace(/[^\p{L}\p{N}]/gu, '')
    .toLowerCase();
}

export function validateDescription(body: string, template: string): string[] {
  if (!words(body))
    return [
      'Add a description explaining what changed, how it was tested, and what users will see.',
    ];
  const required = sections(template.replace(/<!--([\s\S]*?)(?:-->|$)/g, '$1'));
  if (!required.length) throw new Error('The PR template must have at least one section.');
  const actual = sections(body);
  return required
    .filter((section) => {
      const answer = actual.find((candidate) => words(candidate.title) === words(section.title));
      return !answer || !words(answer.text) || words(answer.text) === words(section.text);
    })
    .map((section) => `Add a description: the '${section.title}' section is empty.`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  // Bot exemption belongs here so local runs and Actions make the same decision.
  if (process.env.PR_AUTHOR !== 'dependabot[bot]') {
    const template = readFileSync(new URL('../PULL_REQUEST_TEMPLATE.md', import.meta.url), 'utf8');
    const failures = validateDescription(process.env.PR_BODY ?? '', template);
    for (const failure of failures) error(failure);
    if (failures.length) process.exitCode = 1;
  }
}
