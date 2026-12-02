import { assertCitationIds } from '@/lib/tutor/citations'
import { TutorError } from '@/lib/tutor/errors'
import { packEvidence } from '@/lib/tutor/retrieval'
import type {
  KnowledgePoint,
  RetrievedChunk,
  TutorChapter,
  TutorCourseSummary
} from '@/lib/tutor/types'
import { validateLesson } from '@/lib/tutor/validation'

import {
  generateTutorObject,
  pointLessonSchema,
  readyPointLessonSchema
} from './generation'

type ChapterEvidenceIssue = { knowledgePointId: string } & (
  | { kind: 'missing'; detail: string | null }
  | { kind: 'conflict'; claims: { text: string; sourceId: string }[] }
)

type Chapter = Pick<TutorChapter, 'title' | 'objectives' | 'knowledgePoints'>
type Course = Pick<TutorCourseSummary, 'goal' | 'level' | 'locale'>

export function chapterRetrievalOptions(
  chapter: Chapter,
  point: KnowledgePoint
) {
  const assignedIds = [...new Set(point.sourceIds)]
  const detailed = assignedIds.length >= 6
  const anchorCount = Math.min(8, assignedIds.length)
  const anchorIds = detailed
    ? Array.from(
        { length: anchorCount },
        (_, index) =>
          assignedIds[
            Math.round((index * (assignedIds.length - 1)) / (anchorCount - 1))
          ]
      )
    : assignedIds.slice(0, 2)
  return {
    query: `${chapter.title} ${point.title}`,
    anchorIds,
    detailed,
    limit: detailed ? 10 : 4,
    contextTokenBudget: detailed
      ? 6000
      : Math.max(2000, Math.floor(10000 / chapter.knowledgePoints.length))
  }
}

type PointLessonDraft = ReturnType<typeof pointLessonSchema.parse>
type ReadyLessonDraft = ReturnType<
  typeof readyPointLessonSchema.parse
>['result']
type MissingEvidence = { ask: string; detail: string }
type AnswerEvidence = { sourceId: string; quote: string }

function normalizeEvidenceDecision(
  draft: PointLessonDraft['result'],
  title: string
): PointLessonDraft['result'] {
  if (draft.status !== 'ready') return draft
  const specificState =
    /目前|当前|实时|本机|这台|我们(?:的|团队)|\b(?:current|live|my|our)\b/iu
  if (!specificState.test(title)) return draft
  // A generated lesson can explicitly concede that a requested real-world fact is unavailable.
  const absenceZh =
    /^(?:在)?(?:提供的|所给|给定的|上述|这些|该|本)?(?:文档|摘录|材料|资料|证据|文|书)(?:中|内)?[，,\s]*(?:并)?(?:没有|未能?|无法)(?:提到|提及|提供|记录|给出|找到)|^无法(?:确定|给出)/u
  const absentFromSource =
    /(?:没有|未)在(?:这些|所给|提供的|该)?(?:文档|摘录|材料|资料|证据)(?:中|内)(?:明确)?(?:记录|提及|提供|列出)/u
  const absenceEn =
    /^(?:the\s+)?(?:provided\s+)?(?:sources?|excerpts?|documents?|materials?)\s+(?:do(?:es)? not|did not|cannot)\s+(?:state|mention|provide|report|give|include|show)\b/iu
  const qualification = /但是|不过|然而|但|\bbut\b|\bhowever\b/iu
  const unsupported = draft.answers.find(
    ({ answer }) =>
      (absenceZh.test(answer) ||
        absentFromSource.test(answer) ||
        absenceEn.test(answer)) &&
      !qualification.test(answer)
  )
  return unsupported
    ? {
        status: 'missing_evidence',
        partId: unsupported.partId,
        detail: unsupported.answer
      }
    : draft
}

function requestedParts(title: string) {
  const clauses = title
    .split(/[?？;；]+|[,，]\s*(?=(?:还应|还需))/u)
    .map(clause => clause.trim())
    .filter(Boolean)
    .map(clause => {
      const start = clause.search(
        /[,，]\s*(?=(?:为什么|如何|怎么|能据此|能否|是否|why\b|how\b|can\b|does\b))/iu
      )
      return start === -1 ? clause : clause.slice(start + 1).trim()
    })
  const bounded =
    clauses.length > 6
      ? [...clauses.slice(0, 5), clauses.slice(5).join('; ')]
      : clauses
  const parts = bounded.length ? bounded : [title]
  if (parts.length === 1) {
    const list = parts[0].match(
      /(?:对|给)([^，。？、]{1,18}、[^，。？]{1,38}?)(?=任务|场景|情况|对象)/u
    )
    const items = list?.[1]
      .split(/、|或|和|以及/u)
      .map(item => item.trim())
      .filter(Boolean)
    if (items && items.length > 1 && items.length <= 6)
      return items.map((focus, index) => ({
        id: `q${index + 1}`,
        ask: parts[0],
        focus
      }))
  }
  return parts.map((ask, index) => ({
    id: `q${index + 1}`,
    ask,
    focus: ''
  }))
}

function bindLessonDraft(
  draft: ReadyLessonDraft,
  knowledgePointId: string,
  locale: string
) {
  const bindSection = (section: ReadyLessonDraft['example']) => ({
    ...section,
    knowledgePointId
  })
  const bindQuestion = (
    { criteria, ...question }: ReadyLessonDraft['conceptQuestion'],
    kind: 'concept' | 'practice'
  ) => ({
    ...question,
    knowledgePointId,
    kind,
    rubric: [
      { id: 'r1', criterion: criteria.first, maxScore: 50 },
      { id: 'r2', criterion: criteria.second, maxScore: 50 }
    ]
  })
  return {
    concepts: [
      bindSection({
        title: locale === 'zh-CN' ? '核心回答' : 'Direct answer',
        explanation: draft.answers.map(item => item.answer).join('\n\n'),
        sourceIds: [...new Set(draft.answers.map(item => item.sourceId))]
      }),
      ...draft.concepts.map(bindSection)
    ],
    examples: [bindSection(draft.example)],
    questions: [
      bindQuestion(draft.conceptQuestion, 'concept'),
      bindQuestion(draft.practiceQuestion, 'practice')
    ]
  }
}

type PointLesson = { evidence: RetrievedChunk[]; rechecked: boolean } & (
  | {
      status: 'ready'
      lesson: ReturnType<typeof bindLessonDraft>
      answerEvidence: (AnswerEvidence & { partId: string })[]
    }
  | { status: 'insufficient_evidence'; issue: ChapterEvidenceIssue }
)

export async function generateChapterLesson({
  chapter,
  course,
  point,
  evidence,
  minConcepts,
  ensureActive,
  recoverEvidence,
  contextTokenBudget,
  recheckMissing = true,
  assessEvidence = true
}: {
  chapter: Chapter
  course: Course
  point: KnowledgePoint
  evidence: RetrievedChunk[]
  minConcepts: number
  ensureActive?: () => Promise<void>
  recoverEvidence?: (
    gap: MissingEvidence,
    signal: AbortSignal
  ) => Promise<RetrievedChunk[]>
  contextTokenBudget?: number
  recheckMissing?: boolean
  assessEvidence?: boolean
}): Promise<PointLesson> {
  if (!evidence.length) {
    return {
      status: 'insufficient_evidence',
      issue: { kind: 'missing', knowledgePointId: point.id, detail: null },
      evidence,
      rechecked: false
    }
  }

  let currentEvidence = evidence
  let rechecked = false
  let originalSources = new Map<string, RetrievedChunk>()
  const parts = requestedParts(point.title)
  const chapterData = (previousGap?: MissingEvidence) => {
    originalSources = new Map(
      currentEvidence.map((source, index) => [`s${index + 1}`, source])
    )
    const inputSources = [...originalSources].map(([id, source]) => ({
      id,
      title: source.heading,
      text: source.text
    }))
    return {
      title: chapter.title,
      goal: course.goal,
      level: course.level,
      objectives: chapter.objectives,
      knowledgePoint: point.title,
      requestedParts: parts,
      previousGap,
      evidence: inputSources
    }
  }
  const evidenceInstructions = assessEvidence
    ? 'Use ready when the excerpts answer every requested part, including by a clear inference or a supported negative answer. Use missing_evidence for an essential fact the excerpts omit, such as the current measurements of a particular deployment. Give its partId and name the missing fact. Use conflicting_evidence for a direct unresolved contradiction, citing both claims.'
    : 'Use ready and answer the requested point from the excerpts.'
  const teachingInstructions = `Answer each requestedPart once, using knowledgePoint for the scenario. For a listed case, give the specific action for its focus. For a list question, include the relevant items the excerpt names. Explain the mechanism for a "why" question and check the conclusion. Independent choices do not imply one another. Use each partId (e.g. q1) and one supporting sourceId (e.g. s1). Use ${minConcepts > 1 ? 'one or two' : 'zero to two'} extra concepts only to explain the answer. Cite source IDs in the example and both questions. Label invented examples. Give each question a reference answer and two criteria.`
  const invalid = (message: string) =>
    new TutorError(message, 'INVALID_LESSON_OUTPUT')
  const decide = (draft: PointLessonDraft['result']) =>
    assessEvidence ? normalizeEvidenceDecision(draft, point.title) : draft
  const generated = await generateTutorObject<PointLessonDraft>({
    ensureActive,
    task: 'lesson',
    locale: course.locale,
    schema: assessEvidence ? pointLessonSchema : readyPointLessonSchema,
    prompt: `${evidenceInstructions} ${teachingInstructions}`,
    data: chapterData(),
    recover: async ({ result }, signal) => {
      const draft = decide(result)
      if (draft.status !== 'missing_evidence' || !recheckMissing) return
      rechecked = true
      const part = parts.find(part => part.id === draft.partId)!
      const gap = { ask: part.focus || part.ask, detail: draft.detail }
      if (recoverEvidence) {
        const known = new Set(currentEvidence.map(chunk => chunk.id))
        const additional = (await recoverEvidence(gap, signal))
          .filter(chunk => !known.has(chunk.id))
          .slice(0, 2)
        if (additional.length)
          currentEvidence = packEvidence(
            [...additional, ...currentEvidence],
            [],
            contextTokenBudget
          )
      }
      return {
        data: chapterData(gap),
        instructions:
          'Check whether the excerpts answer the original question by applying their stated rule or distinction. A supported negative answer is ready. Return missing_evidence if an essential fact is still absent.'
      }
    },
    validate: ({ result }) => {
      const draft = decide(result)
      const inputSources = [...originalSources.keys()].map(id => ({ id }))
      if (draft.status === 'ready') {
        const answered = new Set(draft.answers.map(answer => answer.partId))
        if (
          draft.answers.length !== parts.length ||
          answered.size !== parts.length ||
          parts.some(part => !answered.has(part.id))
        )
          throw invalid('Include an answer for each of the requestedParts.')
        validateLesson(
          bindLessonDraft(draft, point.id, course.locale),
          [{ ...point, minConcepts }],
          inputSources
        )
      } else if (draft.status === 'missing_evidence') {
        if (!parts.some(part => part.id === draft.partId))
          throw invalid('Use the partId of a requested part.')
      } else if (draft.status === 'conflicting_evidence') {
        if (
          new Set(draft.claims.map(claim => claim.text)).size !==
          draft.claims.length
        )
          throw new TutorError(
            'List distinct conflicting claims.',
            'INVALID_LESSON_OUTPUT'
          )
        assertCitationIds(
          draft.claims.map(claim => claim.sourceId),
          inputSources
        )
      }
    }
  })
  const result = decide(generated.result)

  if (result.status === 'missing_evidence') {
    return {
      status: 'insufficient_evidence',
      evidence: currentEvidence,
      rechecked,
      issue: {
        kind: 'missing',
        knowledgePointId: point.id,
        detail: result.detail
      }
    }
  }
  if (result.status === 'conflicting_evidence') {
    return {
      status: 'insufficient_evidence',
      evidence: currentEvidence,
      rechecked,
      issue: {
        kind: 'conflict',
        knowledgePointId: point.id,
        claims: result.claims.map(claim => ({
          ...claim,
          sourceId: originalSources.get(claim.sourceId)!.id
        }))
      }
    }
  }

  const lesson = bindLessonDraft(result, point.id, course.locale)
  const restoreSourceIds = <T extends { sourceIds: string[] }>(item: T): T => ({
    ...item,
    sourceIds: item.sourceIds.map(id => originalSources.get(id)!.id)
  })
  return {
    status: 'ready',
    evidence: currentEvidence,
    rechecked,
    answerEvidence: result.answers.map(answer => {
      const source = originalSources.get(answer.sourceId)!
      return { partId: answer.partId, sourceId: source.id, quote: source.text }
    }),
    lesson: {
      concepts: lesson.concepts.map(restoreSourceIds),
      examples: lesson.examples.map(restoreSourceIds),
      questions: lesson.questions.map(restoreSourceIds)
    }
  }
}
