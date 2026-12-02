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
import { resolve } from 'node:path'

import {
  getEmbeddingConfig,
  getEmbeddingIndexKey
} from '../../lib/tutor/embeddings'
import {
  getAllCourseChunks,
  getCourse,
  getCourseDocuments
} from '../../lib/tutor/repository'
import {
  assertIndexVersions,
  CANDIDATE_LIMIT,
  RETRIEVAL_VERSION,
  retrieveEvidenceWithTrace
} from '../../lib/tutor/retrieval'

import { chapterRetrievalOptions } from './runtime/chapter-lesson'

const root = resolve('evals/tutor-rag')
const out = resolve(process.env.EVAL_OUTPUT || resolve(root, 'output'))
const documentHash =
  '2873ba5a87dfb1f7db7ea218811e8f022950916c29fa48d2567a17acdc22b36c'
const courseId =
  process.env.EVAL_COURSE_ID || '661aeab6-afb8-4395-99ba-095afa475fdd'
const userId =
  process.env.EVAL_USER_ID ||
  process.env.ANONYMOUS_USER_ID ||
  'docker-anonymous'
const arms = [
  { mode: 'vector', rerank: false },
  { mode: 'vector', rerank: true },
  { mode: 'hybrid', rerank: false },
  { mode: 'hybrid', rerank: true }
] as const

interface Case {
  id: string
  chapter: string
  point: string
}

function readJson<T>(file: string): T {
  return JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''))
}

function save(file: string, value: unknown) {
  const path = resolve(out, file)
  writeFileSync(path + '.tmp', JSON.stringify(value) + '\n')
  renameSync(path + '.tmp', path)
}

function digest(value: unknown) {
  return createHash('sha256').update(JSON.stringify(value)).digest('hex')
}

async function main() {
  mkdirSync(out, { recursive: true })
  const documents = await getCourseDocuments(userId, courseId)
  if (documents.length !== 1 || documents[0].contentHash !== documentHash)
    throw new Error(
      'Expected a single-document course with the benchmark PDF SHA-256.'
    )
  assertIndexVersions(documents)
  const [course, chunks] = await Promise.all([
    getCourse(userId, courseId),
    getAllCourseChunks(userId, courseId)
  ])
  if (!course || !chunks.length || documents[0].chunkCount !== chunks.length)
    throw new Error('Course or index snapshot is incomplete.')
  const points = course.chapters.flatMap(chapter =>
    chapter.knowledgePoints.map((point, idx) => ({
      id: point.id,
      pos: chapter.position,
      idx: idx + 1,
      chapter: chapter.title,
      point: point.title,
      options: chapterRetrievalOptions(chapter, point)
    }))
  )
  const snapshot = chunks.map(
    ({ id, position, text, regions, heading, parentId }) => ({
      id,
      position,
      text,
      regions,
      heading,
      parentId
    })
  )
  save('chunks.json', snapshot)
  save(
    'points.json',
    points.map(({ options: _options, ...point }) => point)
  )
  const embedding = getEmbeddingConfig()
  const manifest = {
    courseId,
    documentHash,
    chunkHash: digest(snapshot),
    filename: documents[0].filename,
    pages: documents[0].pageCount,
    chunkCount: chunks.length,
    parseVersion: documents[0].parseVersion,
    retrievalVersion: RETRIEVAL_VERSION,
    candidatesPerBranch: CANDIDATE_LIMIT,
    embeddingModel: embedding.model,
    embeddingDimensions: embedding.dimensions,
    indexKey: getEmbeddingIndexKey(),
    rerankModel: process.env.TUTOR_RERANK_MODEL
  }
  save('index.json', manifest)
  if (process.argv.includes('--snapshot')) return
  if (process.argv.includes('--probe')) {
    const { query, limit, contextTokenBudget } = points[0].options
    for (const arm of arms) {
      const { trace } = await retrieveEvidenceWithTrace({
        userId,
        courseId,
        query,
        limit,
        contextTokenBudget,
        ...arm
      })
      console.log(
        JSON.stringify({
          ...arm,
          durationMs: trace.durationMs,
          status: trace.rerank,
          pool: trace.fusedIds.length,
          evidence: trace.evidenceIds.length
        })
      )
    }
    return
  }
  const data = resolve(process.env.EVAL_DATA || resolve(root, 'data'))
  const cases = readdirSync(data)
    .filter(f => /^part-.*\.json$/.test(f))
    .sort()
    .flatMap(f => readJson<Case[]>(resolve(data, f)))
  if (!cases.length || new Set(cases.map(c => c.id)).size !== cases.length)
    throw new Error('No benchmark cases or duplicate case IDs.')
  const map = readJson<Record<string, string>>(resolve(out, 'anchor-map.json'))
  const pointById = new Map(points.map(point => [point.id, point]))
  const casesWithOptions = cases.map(c => {
    const point = pointById.get(map[c.id])
    if (
      !c.chapter?.trim() ||
      !c.point?.trim() ||
      !point?.options.anchorIds.length
    )
      throw new Error(
        'Empty query or missing planned-point mapping for ' + c.id
      )
    return { c, point, query: c.chapter + ' ' + c.point }
  })
  const traceFile = resolve(out, 'traces.jsonl')
  type Saved = {
    id: string
    mode: string
    rerank: boolean
    scenario: string
    fingerprint: string
  }
  const key = (r: Omit<Saved, 'fingerprint'>) =>
    [r.id, r.mode, r.rerank, r.scenario].join('/')
  const prior = new Map<string, string>()
  if (existsSync(traceFile)) {
    const lines = readFileSync(traceFile, 'utf8')
      .trim()
      .split('\n')
      .filter(Boolean)
    for (const line of lines) {
      const row: Saved = JSON.parse(line)
      if (prior.has(key(row)))
        throw new Error('Duplicate saved trace: ' + key(row))
      prior.set(key(row), row.fingerprint)
    }
  }
  for (const [i, { c, point, query }] of casesWithOptions.entries()) {
    const { limit, contextTokenBudget, anchorIds } = point.options
    const order = [
      ...arms.slice(i % arms.length),
      ...arms.slice(0, i % arms.length)
    ]
    const fingerprint = digest({
      manifest,
      query,
      limit,
      contextTokenBudget,
      anchorIds
    })
    for (const arm of order) {
      const scenarios =
        i % 2 ? ['anchored', 'unanchored'] : ['unanchored', 'anchored']
      for (const scenario of scenarios) {
        const input = { id: c.id, ...arm, scenario }
        if (prior.has(key(input))) {
          if (prior.get(key(input)) !== fingerprint)
            throw new Error(
              'Trace inputs changed. Use a fresh output folder: ' + key(input)
            )
          continue
        }
        const selectedAnchors = scenario === 'anchored' ? anchorIds : []
        const { trace } = await retrieveEvidenceWithTrace({
          userId,
          courseId,
          query,
          ...arm,
          limit,
          contextTokenBudget,
          anchorIds: selectedAnchors
        })
        const row = {
          ...input,
          fingerprint,
          query,
          limit,
          contextTokenBudget,
          pointId: point.id,
          anchorIds: selectedAnchors,
          trace
        }
        appendFileSync(traceFile, JSON.stringify(row) + '\n')
      }
    }
    console.log(`Completed ${c.id} (${i + 1}/${cases.length})`)
  }
}

main()
  .then(() => process.exit(0))
  .catch(error => {
    console.error(error instanceof Error ? error.message : 'Evaluation failed')
    process.exit(1)
  })
