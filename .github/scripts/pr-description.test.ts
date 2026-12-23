import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import process from 'node:process';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const script = new URL('./pr-description.mts', import.meta.url);
const template = new URL('../PULL_REQUEST_TEMPLATE.md', import.meta.url);
const complete =
  '## What changed and why\nFix retry handling.\n\n## How it was tested\nRan the retry tests.\n\n## What users will see\nFailed requests retry once.\n';

function run(body: string, author = 'contributor') {
  return spawnSync(process.execPath, [script.pathname], {
    cwd: new URL('../../', import.meta.url),
    encoding: 'utf8',
    env: { PATH: process.env.PATH, PR_BODY: body, PR_AUTHOR: author },
  });
}

for (const body of ['', ' \n\t\r', '<!-- Description goes here. -->']) {
  test(`rejects a blank or comment-only description: ${JSON.stringify(body)}`, () => {
    const result = run(body);
    assert.equal(result.status, 1, result.stderr);
    assert.match(result.stderr, /Add a description/);
    assert.doesNotMatch(result.stderr, /ERR_MODULE_NOT_FOUND|ENOENT/);
  });
}

test('accepts completed sections and optional extra headings', () => {
  assert.equal(run(complete + '\n## Follow-up\nNone.\n').status, 0);
});

test('accepts a clear statement that users will see no change', () => {
  assert.equal(
    run(complete.replace('Failed requests retry once.', 'No visible change.')).status,
    0,
  );
});

for (const title of ['What changed and why', 'How it was tested', 'What users will see']) {
  for (const content of [
    '',
    '  \t',
    '<!-- Fill this in. -->',
    '- [ ]',
    '- [x]',
    '- [X]',
    '```text\n```',
    '~~~~ts\n~~~~',
    '** **',
  ]) {
    test(`rejects an empty ${title} section containing ${JSON.stringify(content)}`, () => {
      const body = complete.replace(new RegExp(`(## ${title}\\n)[^\\n]+`), `$1${content}`);
      const result = run(body);
      assert.equal(result.status, 1, result.stderr);
      assert.ok(result.stderr.includes(`'${title}' section is empty`), result.stderr);
    });
  }
  test(`rejects a missing ${title} heading`, () => {
    const result = run(complete.replace(`## ${title}`, '## Other details'));
    assert.equal(result.status, 1, result.stderr);
    assert.ok(result.stderr.includes(`'${title}' section is empty`), result.stderr);
  });
}

test('rejects the unchanged repository template', () => {
  assert.equal(run(readFileSync(template, 'utf8')).status, 1);
});

test('accepts content after HTML comments and handles CRLF headings', () => {
  const body = complete
    .replace('Ran the retry tests.', '<!-- Describe testing. -->\nRan the retry tests.')
    .replaceAll('\n', '\r\n');
  assert.equal(run(body).status, 0);
});

test('does not count headings inside fenced code as completed sections', () => {
  for (const fence of ['```', '~~~~']) {
    assert.equal(run(`${fence}\n${complete}${fence}\n`).status, 1);
  }
});

test('keeps a nested heading from filling the preceding empty section', () => {
  const body = complete.replace('Ran the retry tests.', '## Extra details\nSome extra text.');
  assert.equal(run(body).status, 1);
});

test('skips an empty Dependabot description but validates other bots', () => {
  assert.equal(run('', 'dependabot[bot]').status, 0);
  assert.equal(run('', 'renovate[bot]').status, 1);
});

test('treats shell syntax and workflow commands as text without printing or executing them', () => {
  const body = complete.replace(
    'Fix retry handling.',
    '$(exit 73) `exit 74` "quotes"\n::error::untrusted message',
  );
  const result = run(body);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stdout + result.stderr, '');
});

test('template sections and visible placeholders come from the template', async () => {
  const { validateDescription } = await import(script.href);
  const custom = '## Reason\nDescribe the reason here.\n\n## Evidence\n<!-- Add evidence. -->\n';
  const check = (body: string) => validateDescription(body, custom);
  assert.deepEqual(check('## Reason\nDescribe the reason here.\n## Evidence\nPassed.\n'), [
    "Add a description: the 'Reason' section is empty.",
  ]);
  assert.deepEqual(check('## Reason\n**Describe the reason here.**\n## Evidence\nPassed.\n'), [
    "Add a description: the 'Reason' section is empty.",
  ]);
  assert.deepEqual(check('## Reason\nFix a bug.\n## Evidence\n<!-- Add evidence. -->\n'), [
    "Add a description: the 'Evidence' section is empty.",
  ]);
  assert.deepEqual(check('## Reason\nFix a bug.\n## Evidence\nPassed.\n'), []);
});

test('description workflow handles body edits and ready-for-review events without path filters', () => {
  const workflow = readFileSync(
    new URL('../workflows/pr-description.yml', import.meta.url),
    'utf8',
  );
  assert.match(
    workflow,
    /^ {2}pull_request:\n {4}types: \[opened, edited, synchronize, reopened, ready_for_review\]$/m,
  );
  assert.doesNotMatch(workflow, /pull_request_target|paths(?:-ignore)?:|branches(?:-ignore)?:/);
  assert.match(workflow, /^permissions:\n {2}contents: read\n/m);
  assert.match(workflow, /^jobs:\n {2}description:\n {4}runs-on: ubuntu-latest\n/m);
  assert.doesNotMatch(workflow, /^ {4}if:/m, 'the job must report success for Dependabot');
  for (const [, reference] of workflow.matchAll(/^\s*(?:- )?uses: (\S+)/gm)) {
    assert.match(reference, /@[a-f0-9]{40}$/);
  }
});

test('description workflow passes untrusted input through the environment and runs the tested script', () => {
  const workflow = readFileSync(
    new URL('../workflows/pr-description.yml', import.meta.url),
    'utf8',
  );
  const commands = [...workflow.matchAll(/^ {8}run: (.+)$/gm)].map((match) => match[1]);
  assert.deepEqual(commands, [
    'node --test .github/scripts/pr-description.test.ts',
    'node .github/scripts/pr-description.mts',
  ]);
  assert.ok(commands.every((command) => !command.includes('${{')));
  assert.match(workflow, /^ {10}PR_BODY: \$\{\{ github.event.pull_request.body \}\}$/m);
  assert.match(workflow, /^ {10}PR_AUTHOR: \$\{\{ github.event.pull_request.user.login \}\}$/m);
});

test('rejects template instructions copied out of HTML comments', async () => {
  const { validateDescription } = await import(script.href);
  const custom =
    '## Reason\n<!-- Describe the reason here. -->\n## Evidence\n<!-- List the results. -->\n';
  assert.deepEqual(
    validateDescription('## Reason\nDescribe the reason here.\n## Evidence\nPassed.\n', custom),
    ["Add a description: the 'Reason' section is empty."],
  );
});

test('a top-level heading ends the preceding section and subheadings keep their answers', async () => {
  const { validateDescription } = await import(script.href);
  const custom = '## Reason\n<!-- Add a reason. -->\n';
  assert.deepEqual(validateDescription('## Reason\n# Appendix\nExtra text.\n', custom), [
    "Add a description: the 'Reason' section is empty.",
  ]);
  assert.deepEqual(validateDescription('## Reason\n### Details\nFix retries.\n', custom), []);
});

test('a shorter or different fence does not turn code into template sections', () => {
  assert.equal(run(`~~~~text\n~~~\n${complete}~~~~\n`).status, 1);
  assert.equal(run(`~~~text\n\x60\x60\x60\n${complete}~~~\n`).status, 1);
});

test('a template without section headings cannot disable validation', async () => {
  const { validateDescription } = await import(script.href);
  assert.throws(
    () => validateDescription(complete, 'No headings.'),
    /The PR template must have at least one section/,
  );
});

test('an absent body is empty and importing the validator does not run the CLI', () => {
  const env = { PATH: process.env.PATH };
  const missing = spawnSync(process.execPath, [script.pathname], { env, encoding: 'utf8' });
  assert.equal(missing.status, 1);
  assert.match(missing.stderr, /Add a description/);
  const imported = spawnSync(
    process.execPath,
    ['--input-type=module', '-e', `await import(${JSON.stringify(script.href)})`],
    { env, encoding: 'utf8' },
  );
  assert.equal(imported.status, 0, imported.stderr);
  assert.equal(imported.stdout + imported.stderr, '');
});
