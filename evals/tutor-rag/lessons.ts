import { createHash } from 'node:crypto'
import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  writeFileSync
} from 'node:fs'
import { join } from 'node:path'

import { getTutorModelId } from '../../lib/tutor/config'
import type { RetrievedChunk } from '../../lib/tutor/types'

import { generateChapterLesson } from './runtime/chapter-lesson'

type Sample = { id: string; split: string; chapter: string; point: string }
type Run = {
  id: string
  scenario: string
  mode: 'vector' | 'hybrid'
  rerank: boolean
  limit: number
  anchorIds?: string[]
  trace: { evidenceIds: string[] }
}

const dir = join(process.cwd(), 'evals', 'tutor-rag')
const out = join(dir, 'output')
const destination = join(out, 'lessons')
const read = (file: string) => readFileSync(file, 'utf8').replace(/^\uFEFF/, '')
const json = (file: string) => JSON.parse(read(file))
const hash = (text: string) => createHash('sha256').update(text).digest('hex')
const failuresByKey = new Map<string, number>()

// Restore only terminal delimiters. Never infer a value, field or string.
function closeJsonObject(value: string): string | undefined {
  const stack: string[] = []
  let quoted = false
  let escaped = false
  for (let i = 0; i < value.length; i++) {
    const c = value[i]
    if (quoted) {
      if (escaped) escaped = false
      else if (c === '\\') escaped = true
      else if (c === '"') quoted = false
    } else if (c === '"') quoted = true
    else if (c === '{' || c === '[') stack.push(c === '{' ? '}' : ']')
    else if (c === '}' || c === ']') {
      if (!stack.length && /^[}\]\s]+$/.test(value.slice(i)))
        return value.slice(0, i)
      if (stack.pop() !== c) return
    }
  }
  if (!quoted && stack.length > 0 && stack.length <= 3)
    return value + stack.reverse().join('')
}

function unwrapJsonResponse(jsonMode: boolean) {
  const fetchOriginal = globalThis.fetch
  globalThis.fetch = async (input, init) => {
    const endpoint = input instanceof Request ? input.url : String(input)
    if (
      jsonMode &&
      typeof init?.body === 'string' &&
      endpoint.startsWith('https://api.deepseek.com/') &&
      endpoint.endsWith('/chat/completions')
    ) {
      const body = JSON.parse(init.body)
      init = {
        ...init,
        body: JSON.stringify({
          ...body,
          response_format: { type: 'json_object' }
        })
      }
    }
    const response = await fetchOriginal(input, init)
    if (!response.ok || !endpoint.startsWith('https://api.deepseek.com/'))
      return response
    const data = await response.clone().json()
    const message = data.choices?.[0]?.message
    const content = message?.content
    if (typeof content !== 'string') return response
    const fence = /^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$/i.exec(content)
    let normalized = fence?.[1] || content
    try {
      JSON.parse(normalized)
    } catch {
      if (!jsonMode) return response
      const repaired = closeJsonObject(normalized)
      if (!repaired) return response
      try {
        JSON.parse(repaired)
      } catch {
        return response
      }
      normalized = repaired
    }
    if (normalized === content) return response
    message.content = normalized
    const headers = new Headers(response.headers)
    headers.delete('content-length')
    headers.delete('content-encoding')
    return new Response(JSON.stringify(data), {
      status: response.status,
      headers
    })
  }
}

async function batch() {
  const model = getTutorModelId()
  const base = new URL(process.env.OPENAI_COMPATIBLE_API_BASE_URL || '')
  if (
    base.origin !== 'https://api.deepseek.com' ||
    !model.startsWith('openai-compatible:')
  )
    throw new Error(
      'This benchmark is configured for the authorized DeepSeek endpoint.'
    )
  const cases = new Map<string, Sample>()
  for (const part of ['a', 'b']) {
    for (const sample of json(
      join(dir, 'data', `part-${part}.json`)
    ) as Sample[])
      if (sample.split === 'test') cases.set(sample.id, sample)
  }
  if (cases.size !== 80) throw new Error('Expected 80 holdout samples.')
  const chunks = new Map<string, RetrievedChunk>(
    (json(join(out, 'chunks.json')) as RetrievedChunk[]).map(chunk => [
      chunk.id,
      chunk
    ])
  )
  const seen = new Set<string>()
  const tracePath = join(out, 'traces.jsonl')
  const lines = existsSync(tracePath)
    ? read(tracePath).split('\n').slice(0, -1)
    : []
  const recovery = process.argv.includes('--json-recovery')
  const priorErrors = new Map<string, number>()
  const errorFile = join(out, 'generation-errors.jsonl')
  if (recovery && existsSync(errorFile)) {
    for (const line of read(errorFile).split('\n').filter(Boolean)) {
      const e = JSON.parse(line)
      const key = e.id + '/' + e.arm
      priorErrors.set(key, (priorErrors.get(key) || 0) + 1)
    }
  }
  const runs: Run[] = lines
    .filter(Boolean)
    .map(line => JSON.parse(line))
    .filter(run => cases.has(run.id) && run.scenario === 'anchored')
  for (const run of runs) {
    const key = [run.id, run.mode, run.rerank].join('/')
    if (seen.has(key)) throw new Error('Duplicate holdout response ' + key)
    seen.add(key)
  }
  mkdirSync(destination, { recursive: true })
  const runtimeCode = hash(
    [
      'runtime/chapter-lesson.ts',
      'runtime/generation.ts',
      '../../lib/tutor/validation.ts'
    ]
      .map(file => read(join(dir, file)).replaceAll('\r\n', '\n'))
      .join('\n')
  )
  // The archived lessons fingerprinted the original workspace source bytes.
  // Only the exact relocated runtime inherits their cache namespace.
  const lessonCode =
    runtimeCode ===
    '011c3a2bff20c7c5308870dfe31e60927a5d0623c39a8944093a0be7b1c11e76'
      ? '73ff27f7fcc1af0ea7fa0e038c1dc1c23ba3e37476325e4e57409dc90dbe1813'
      : runtimeCode
  const concurrency = Number(process.env.EVAL_CONCURRENCY || 8)
  if (!Number.isInteger(concurrency) || concurrency < 1 || concurrency > 24)
    throw new Error('Use a concurrency between 1 and 24.')
  let cursor = 0
  let completed = 0
  let generated = 0
  let failures = 0
  const worker = async () => {
    while (cursor < runs.length) {
      const run = runs[cursor++]
      const sample = cases.get(run.id)!
      const arm = run.mode + (run.rerank ? '+rerank' : '')
      if (recovery && (priorErrors.get(run.id + '/' + arm) || 0) < 4) continue
      const evidence = run.trace.evidenceIds.map(id => {
        const chunk = chunks.get(id)
        if (!chunk) throw new Error('Unknown chunk ' + id)
        return chunk
      })
      const anchorIds = run.anchorIds || []
      const minConcepts =
        run.limit === 10 &&
        new Set(
          evidence.filter(c => anchorIds.includes(c.id)).map(c => c.parentId)
        ).size >= 3
          ? 2
          : 1
      const fingerprint = hash(
        JSON.stringify([
          lessonCode,
          model,
          sample.point,
          sample.chapter,
          minConcepts,
          evidence.map(c => [c.id, c.heading, c.text])
        ])
      )
      const file = join(destination, `${run.id}.${arm}.json`)
      if (existsSync(file)) {
        if (json(file).fingerprint !== fingerprint)
          throw new Error('Stale result ' + file)
        completed++
        continue
      }
      if ((failuresByKey.get(file) || 0) >= 4) continue
      const point = { id: sample.id, title: sample.point, sourceIds: anchorIds }
      try {
        // Freeze evidence so all quality changes can be attributed to the measured first pass.
        const result = await generateChapterLesson({
          point,
          chapter: {
            title: sample.chapter,
            objectives: [],
            knowledgePoints: [point]
          },
          course: {
            goal: '基于教材准确理解这个知识点',
            level: 'intermediate',
            locale: 'zh-CN'
          },
          evidence,
          minConcepts,
          recheckMissing: false
        })
        const { evidence: sources, ...lesson } = result
        const record = {
          id: sample.id,
          arm,
          fingerprint,
          model,
          formatMode: process.argv.includes('--json-recovery')
            ? 'json_object_retry'
            : 'tutor',
          evidenceIds: sources.map(c => c.id),
          ...lesson,
          ...(result.status === 'ready' && {
            answerEvidence: result.answerEvidence.map(
              ({ partId, sourceId }) => ({
                partId,
                sourceId
              })
            )
          })
        }
        writeFileSync(file + '.tmp', JSON.stringify(record), 'utf8')
        renameSync(file + '.tmp', file)
        completed++
        generated++
      } catch (error) {
        failures++
        const code =
          error && typeof error === 'object' && 'code' in error
            ? String(error.code)
            : 'ERROR'
        console.error('Generation failed', sample.id, arm, code)
        failuresByKey.set(file, (failuresByKey.get(file) || 0) + 1)
        appendFileSync(
          join(out, 'generation-errors.jsonl'),
          JSON.stringify({ id: sample.id, arm, code }) + '\n'
        )
        if (code === 'TEACHING_MODEL_ACCESS') throw new Error(code)
      }
    }
  }
  await Promise.all(Array.from({ length: concurrency }, worker))
  if (generated || failures)
    console.log(
      'Holdout lessons',
      completed,
      '/ 320; failed in batch',
      failures
    )
  return { completed, failures, available: runs.length, generated }
}
async function main() {
  const follow = process.argv.includes('--follow')
  const deadline = Date.now() + 3 * 3600_000
  unwrapJsonResponse(process.argv.includes('--json-recovery'))
  for (;;) {
    const { completed, failures, available, generated } = await batch()
    if (process.argv.includes('--json-recovery')) {
      if (
        readdirSync(destination).filter(f => f.endsWith('.json')).length === 320
      )
        return
      if (!follow && !failures) return
      if (follow && Date.now() < deadline) {
        await new Promise(r => setTimeout(r, 12000))
        continue
      }
    }
    if (completed === 320) return
    if (
      !follow ||
      Date.now() >= deadline ||
      (available === 320 && !generated && !failures)
    ) {
      throw new Error(
        `Only ${completed}/320 scored contexts have generated lessons.`
      )
    }
    await new Promise(r => setTimeout(r, 8000))
  }
}
main().catch(e => {
  console.error(e.message)
  process.exitCode = 1
})
