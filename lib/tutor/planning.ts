import { createHash } from 'node:crypto'
import { z } from 'zod'

import { countTokens } from './chunking'
import { TutorError } from './errors'
import { generateTutorObject } from './generation'

export interface PlanningNote {
  id: string
  title: string
  summary: string
  sourceIds: string[]
}

/** The notes already contain model-extracted topics and original source IDs. */
export function buildDetailedRoute(
  notes: PlanningNote[],
  orderedSourceIds: string[],
  title: string,
  locale: string
) {
  const sourceOrder = new Map(orderedSourceIds.map((id, index) => [id, index]))
  const ordered = notes
    .map(note => ({
      note,
      position: note.sourceIds.reduce(
        (first, id) => Math.min(first, sourceOrder.get(id) ?? Infinity),
        Infinity
      )
    }))
    .sort((left, right) => left.position - right.position)
    .map(entry => entry.note)

  const chapterCount = Math.min(
    notes.length,
    24,
    Math.max(14, Math.ceil(notes.length / 3))
  )
  const chapters = Array.from({ length: chapterCount }, (_, index) => {
    const group = ordered.slice(
      Math.floor((index * ordered.length) / chapterCount),
      Math.floor(((index + 1) * ordered.length) / chapterCount)
    )
    return {
      title: group
        .slice(0, 2)
        .map(note => note.title)
        .join(locale === 'zh-CN' ? ' / ' : ' and ')
        .slice(0, 180),
      summary: group.map(note => note.summary.slice(0, 230)).join('\n\n'),
      objectives: group.map(note =>
        locale === 'zh-CN' ? `解释${note.title}` : `Explain ${note.title}`
      ),
      knowledgePoints: group.map(note => ({
        title: note.title,
        topicIds: [note.id]
      }))
    }
  })
  return {
    title: `${title.slice(0, 135)}${locale === 'zh-CN' ? ' · 精读课' : ' · In-depth course'}`,
    chapters
  }
}

export const PLANNING_COMPACTION_VERSION = 'tutor-planning-compaction-v1'
export const PLANNING_TOKEN_BUDGET = 16_000
export const PLANNING_TOPIC_LIMIT = 80
export const COMPACTION_BATCH_TOKEN_BUDGET = 6500
export const MAX_COMPACTION_LAYERS = 3
const MAX_TOPICS_PER_BATCH = 12

const compactTopicsSchema = z.object({
  topics: z
    .array(
      z.object({
        title: z.string().min(1).max(180),
        summary: z.string().min(1).max(600),
        unitIds: z.array(z.string()).min(1)
      })
    )
    .min(1)
    .max(MAX_TOPICS_PER_BATCH)
})

const planningNoteSchema = z.object({
  id: z.string().min(1),
  title: z.string().min(1).max(180),
  summary: z.string().min(1).max(600),
  sourceIds: z.array(z.string().min(1)).min(1)
})

function promptUnits(notes: PlanningNote[]) {
  return notes.map(({ id, title, summary }) => ({ id, title, summary }))
}

/** The course planner receives these fields, never the potentially large list
 * of raw evidence IDs, which remains available in server-side notes. */
export function planningPayloadTokens(notes: PlanningNote[]): number {
  return countTokens(JSON.stringify(promptUnits(notes)))
}

function fitsPlan(notes: PlanningNote[]): boolean {
  return (
    notes.length <= PLANNING_TOPIC_LIMIT &&
    planningPayloadTokens(notes) <= PLANNING_TOKEN_BUDGET
  )
}

function planningLimit(): TutorError {
  return new TutorError(
    'This material is too large to organize reliably in one course. Split the documents into smaller learning courses and try again.',
    'PLANNING_LIMIT',
    422
  )
}

function batchesFor(notes: PlanningNote[]): PlanningNote[][] {
  const batches: PlanningNote[][] = []
  // Estimate each unit once instead of re-encoding the whole growing batch.
  // JSON separators can change boundary token merges; the exact check below
  // remains authoritative and splits an oversized group without dropping it.
  const envelopeTokens = countTokens('{"units":[]}') + 8
  let batch: PlanningNote[] = []
  let estimatedTokens = envelopeTokens
  const appendChecked = (group: PlanningNote[]): void => {
    if (
      countTokens(JSON.stringify({ units: promptUnits(group) })) <=
      COMPACTION_BATCH_TOKEN_BUDGET
    ) {
      batches.push(group)
      return
    }
    if (group.length === 1) throw planningLimit()
    const middle = Math.ceil(group.length / 2)
    appendChecked(group.slice(0, middle))
    appendChecked(group.slice(middle))
  }
  for (const note of notes) {
    const size = countTokens(JSON.stringify(promptUnits([note])[0])) + 2
    if (
      batch.length &&
      estimatedTokens + size > COMPACTION_BATCH_TOKEN_BUDGET
    ) {
      appendChecked(batch)
      batch = []
      estimatedTokens = envelopeTokens
    }
    batch.push(note)
    estimatedTokens += size
  }
  if (batch.length) appendChecked(batch)
  return batches
}

function sameSources(left: PlanningNote[], right: PlanningNote[]): boolean {
  const expected = new Set(left.flatMap(note => note.sourceIds))
  const actual = new Set(right.flatMap(note => note.sourceIds))
  return (
    expected.size === actual.size && [...actual].every(id => expected.has(id))
  )
}

function validCheckpoint(
  value: PlanningNote[] | undefined,
  input: PlanningNote[],
  key: string
): value is PlanningNote[] {
  if (!value || !value.length || value.length > MAX_TOPICS_PER_BATCH * 2)
    return false
  if (
    value.some(
      (note, index) =>
        !planningNoteSchema.safeParse(note).success ||
        note.id !== `${key}-${index}`
    )
  )
    return false
  return sameSources(input, value)
}

/** Compress only the planning index. Every input note must be covered, and all
 * original evidence IDs survive so lessons still retrieve and cite source text. */
export async function compactPlanningNotes({
  notes,
  locale,
  checkpoint,
  saveCheckpoint,
  ensureActive
}: {
  notes: PlanningNote[]
  locale: string
  checkpoint: Record<string, PlanningNote[]>
  saveCheckpoint: (map: Record<string, PlanningNote[]>) => Promise<void>
  ensureActive?: () => Promise<void>
}): Promise<PlanningNote[]> {
  await ensureActive?.()
  if (
    new Set(notes.map(note => note.id)).size !== notes.length ||
    notes.some(
      note => !note.id || !note.title || !note.summary || !note.sourceIds.length
    )
  ) {
    throw new TutorError(
      'The learning topic index is invalid. Please retry creating the course.',
      'INVALID_PLANNING_NOTES',
      422
    )
  }
  if (fitsPlan(notes)) return notes
  let current = notes
  for (let layer = 0; layer < MAX_COMPACTION_LAYERS; layer++) {
    const next: PlanningNote[] = []
    for (const batch of batchesFor(current)) {
      await ensureActive?.()
      // Contents and provenance are included as well as IDs: reusing an ID
      // after a model/prompt change must not reuse a different summary.
      const digest = createHash('sha256')
        .update(
          JSON.stringify({
            version: PLANNING_COMPACTION_VERSION,
            locale,
            layer,
            notes: batch
          })
        )
        .digest('hex')
      const key = `compact-${digest.slice(0, 32)}`
      if (!validCheckpoint(checkpoint[key], batch, key)) {
        // Use short batch-local IDs in the model exchange. Persistent note
        // IDs and evidence mappings remain under server control.
        const units = promptUnits(batch).map((note, index) => ({
          ...note,
          id: `u${index + 1}`
        }))
        const byUnitId = new Map(
          units.map((unit, index) => [unit.id, batch[index]])
        )
        const summarize = (group: typeof units) => {
          const allowed = new Set(group.map(unit => unit.id))
          return generateTutorObject({
            schema: compactTopicsSchema,
            ensureActive,
            task: 'compact-plan',
            locale,
            prompt: `Merge related planning notes into about three to six teachable topics when possible. Use at most ${MAX_TOPICS_PER_BATCH} topics when needed for full coverage. Use two or three short sentences per summary, preserving important qualifications, prerequisites, and distinct concepts. Copy every supplied unit ID into unitIds at least once. Use only supplied IDs. Example JSON shape: {"topics":[{"title":"Topic","summary":"Concise summary.","unitIds":[${JSON.stringify(group[0].id)}]}]}. Use IDs and prose from the actual input. Do not invent facts or omit uncommon topics.`,
            data: { units: group },
            validate: value => {
              const covered = new Set(
                value.topics.flatMap(topic => topic.unitIds)
              )
              if (
                covered.size !== allowed.size ||
                [...covered].some(id => !allowed.has(id))
              ) {
                throw new Error(
                  'The compacted planning index has missing or unknown input IDs.'
                )
              }
            }
          })
        }
        let topics
        try {
          topics = (await summarize(units)).topics
        } catch (error) {
          if (
            !(error instanceof TutorError) ||
            error.code !== 'GENERATION_FAILED' ||
            units.length < 2
          )
            throw error
          // Checkpoint the smaller requests only after both halves pass.
          const middle = Math.ceil(units.length / 2)
          topics = [
            ...(await summarize(units.slice(0, middle))).topics,
            ...(await summarize(units.slice(middle))).topics
          ]
        }
        await ensureActive?.()
        const compacted: PlanningNote[] = topics.map((topic, index) => ({
          id: `${key}-${index}`,
          title: topic.title,
          summary: topic.summary,
          sourceIds: [
            ...new Set(topic.unitIds.flatMap(id => byUnitId.get(id)!.sourceIds))
          ]
        }))
        if (!sameSources(batch, compacted))
          throw new Error('Planning compaction lost source references.')
        // Save the whole map (including extraction checkpoints). Only publish
        // the new in-memory entry after persistence succeeds.
        const updated = { ...checkpoint, [key]: compacted }
        await saveCheckpoint(updated)
        checkpoint[key] = compacted
      }
      next.push(...checkpoint[key])
    }
    current = next
    if (fitsPlan(current)) {
      if (!sameSources(notes, current))
        throw new Error('Planning compaction lost source references.')
      return current
    }
  }
  throw planningLimit()
}
