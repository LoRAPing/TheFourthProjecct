// 이 파일은 scripts/gen-schemas.mjs 가 contracts/openapi.json 에서 만든다. 손으로 고치지 않는다 (npm run gen:api).
// 서버 형식(snake_case) zod 스키마(*Raw), 화면 타입(camelCase), 서버 → 화면 변환 함수(to*), 화면 → 서버 요청 본문 함수(to*Body),
// 요청 제약 상수(*_MAX_LENGTH · *_PATTERN · *_MAXIMUM).

import { z } from "zod";

import type { components } from "./openapi";

type Schemas = components["schemas"];

/** AnswerStatus 값 목록 */
export const ANSWER_STATUSES = ["answered", "needs_clarification", "abstained", "error"] as const;
/** ANSWER_STATUSES 의 값 하나 */
export type AnswerStatus = (typeof ANSWER_STATUSES)[number];
/** AnswerStatus 검증 */
export const answerStatusSchema = z.enum(ANSWER_STATUSES);

/** ErrorCode 값 목록 */
export const ERROR_CODES = [
  "index_not_ready",
  "retrieval_failed",
  "model_timeout",
  "model_failed",
  "output_invalid",
  "ingest_failed",
  "invalid_input",
  "session_not_found",
  "internal",
] as const;
/** ERROR_CODES 의 값 하나 */
export type ErrorCode = (typeof ERROR_CODES)[number];
/** ErrorCode 검증 */
export const errorCodeSchema = z.enum(ERROR_CODES);

/** ApiError 서버 형식 검증 */
export const apiErrorRaw = z.object({
  error_code: errorCodeSchema,
  message: z.string(),
});

/** ApiError 화면 형식 */
export interface ApiError {
  errorCode: ErrorCode;
  message: string;
}

/** ApiError 서버 형식 → 화면 형식 */
export function toApiError(raw: z.output<typeof apiErrorRaw>): ApiError {
  return {
    errorCode: raw.error_code,
    message: raw.message,
  };
}

/** 출처 한 건 */
export const citationRaw = z.object({
  book_id: z.string(),
  file_name: z.string(),
  page: z.number().int().min(1).nullable().optional(),
  source_id: z.string(),
});

/** 출처 한 건 */
export interface Citation {
  /** 문서 식별자 (Chunk.doc_id. 파일 이름에서 .md 를 뺀 값) */
  bookId: string;
  /** 출처 (Chunk.source. 예: 가나전자_주식소각결정.md) */
  fileName: string;
  /** 쪽 번호 (첫 쪽 = 1). 쪽수가 없는 문서(FinDart 공시)는 null · 서버가 보내지 않으면 null */
  page: number | null;
  /** 요청 안에서만 유효하다. 화면에 보이지 않는다 */
  sourceId: string;
}

/** Citation 서버 형식 → 화면 형식 */
export function toCitation(raw: z.output<typeof citationRaw>): Citation {
  return {
    bookId: raw.book_id,
    fileName: raw.file_name,
    page: raw.page ?? null,
    sourceId: raw.source_id,
  };
}

/** ValidationError 서버 형식 검증 */
export const validationErrorRaw = z.object({
  ctx: z.record(z.string(), z.unknown()).optional(),
  input: z.unknown().optional(),
  loc: z.array(z.union([z.string(), z.number().int()])),
  msg: z.string(),
  type: z.string(),
});

/** ValidationError 화면 형식 */
export interface ValidationError {
  /** 서버가 보내지 않으면 null */
  ctx: Record<string, unknown> | null;
  input: unknown;
  loc: (string | number)[];
  msg: string;
  type: string;
}

/** ValidationError 서버 형식 → 화면 형식 */
export function toValidationError(raw: z.output<typeof validationErrorRaw>): ValidationError {
  return {
    ctx: raw.ctx ?? null,
    input: raw.input,
    loc: raw.loc,
    msg: raw.msg,
    type: raw.type,
  };
}

/** HTTPValidationError 서버 형식 검증 */
export const httpValidationErrorRaw = z.object({
  detail: z.array(validationErrorRaw).optional(),
});

/** HTTPValidationError 화면 형식 */
export interface HTTPValidationError {
  /** 서버가 보내지 않으면 빈 목록 */
  detail: ValidationError[];
}

/** HTTPValidationError 서버 형식 → 화면 형식 */
export function toHTTPValidationError(
  raw: z.output<typeof httpValidationErrorRaw>,
): HTTPValidationError {
  return {
    detail: (raw.detail ?? []).map((item) => toValidationError(item)),
  };
}

/** RetrievalMode 값 목록 */
export const RETRIEVAL_MODES = ["naive", "hybrid", "hybrid_rerank"] as const;
/** RETRIEVAL_MODES 의 값 하나 */
export type RetrievalMode = (typeof RETRIEVAL_MODES)[number];
/** RetrievalMode 검증 */
export const retrievalModeSchema = z.enum(RETRIEVAL_MODES);

/** GET /health 응답 */
export const healthResponseRaw = z.object({
  embedder_id: z.string().nullable().optional(),
  index_name: z.string().nullable().optional(),
  index_ready: z.boolean(),
  status: z.literal("ok").default("ok"),
  supported_modes: z.array(retrievalModeSchema).optional(),
});

/** GET /health 응답 */
export interface HealthResponse {
  /** 서버가 보내지 않으면 null */
  embedderId: string | null;
  /** 서버가 보내지 않으면 null */
  indexName: string | null;
  /** false 면 서버는 떴지만 검색 인덱스가 준비되지 않았다 */
  indexReady: boolean;
  status: "ok";
  /** 서버가 지원하는 검색 방식. 비어 있으면 알려 주지 않은 것 · 서버가 보내지 않으면 빈 목록 */
  supportedModes: RetrievalMode[];
}

/** HealthResponse 서버 형식 → 화면 형식 */
export function toHealthResponse(raw: z.output<typeof healthResponseRaw>): HealthResponse {
  return {
    embedderId: raw.embedder_id ?? null,
    indexName: raw.index_name ?? null,
    indexReady: raw.index_ready,
    status: raw.status,
    supportedModes: raw.supported_modes ?? [],
  };
}

/** ModelRole 값 목록 */
export const MODEL_ROLES = ["base", "tuned", "judge"] as const;
/** MODEL_ROLES 의 값 하나 */
export type ModelRole = (typeof MODEL_ROLES)[number];
/** ModelRole 검증 */
export const modelRoleSchema = z.enum(MODEL_ROLES);

/** 응답 부가 정보. 모르는 값은 0 이 아니라 null 이다 */
export const queryMetaRaw = z.object({
  adapter_commit_sha: z.string().nullable().optional(),
  cache_hit: z.boolean().default(false),
  cost_usd: z.number().nullable().optional(),
  input_tokens: z.number().int().nullable().optional(),
  latency_ms: z.number().nullable().optional(),
  model_name: z.string().nullable().optional(),
  model_role: modelRoleSchema.nullable().optional(),
  output_tokens: z.number().int().nullable().optional(),
  prompt_version: z.string().nullable().optional(),
  retrieval_mode: retrievalModeSchema,
  trace_id: z.string().nullable().optional(),
});

/** 응답 부가 정보. 모르는 값은 0 이 아니라 null 이다 */
export interface QueryMeta {
  /** 서버가 보내지 않으면 null */
  adapterCommitSha: string | null;
  /** 캐시에서 꺼낸 응답 */
  cacheHit: boolean;
  /** 서버가 보내지 않으면 null */
  costUsd: number | null;
  /** 서버가 보내지 않으면 null */
  inputTokens: number | null;
  /** 서버가 보내지 않으면 null */
  latencyMs: number | null;
  /** 서버가 보내지 않으면 null */
  modelName: string | null;
  /** 서버가 보내지 않으면 null */
  modelRole: ModelRole | null;
  /** 서버가 보내지 않으면 null */
  outputTokens: number | null;
  /** 서버가 보내지 않으면 null */
  promptVersion: string | null;
  /** 실제로 쓴 검색 방식 */
  retrievalMode: RetrievalMode;
  /** 서버가 보내지 않으면 null */
  traceId: string | null;
}

/** QueryMeta 서버 형식 → 화면 형식 */
export function toQueryMeta(raw: z.output<typeof queryMetaRaw>): QueryMeta {
  return {
    adapterCommitSha: raw.adapter_commit_sha ?? null,
    cacheHit: raw.cache_hit,
    costUsd: raw.cost_usd ?? null,
    inputTokens: raw.input_tokens ?? null,
    latencyMs: raw.latency_ms ?? null,
    modelName: raw.model_name ?? null,
    modelRole: raw.model_role ?? null,
    outputTokens: raw.output_tokens ?? null,
    promptVersion: raw.prompt_version ?? null,
    retrievalMode: raw.retrieval_mode,
    traceId: raw.trace_id ?? null,
  };
}

/** QueryRequest.question 최대 길이 (계약 maxLength) */
export const QUERY_REQUEST_QUESTION_MAX_LENGTH = 500;

/** QueryRequest.session_id 형식 (계약 pattern) */
export const QUERY_REQUEST_SESSION_ID_PATTERN = new RegExp("^[A-Za-z0-9_-]{8,128}$");

/** QueryRequest 화면 형식 (요청). 선택 여부는 계약 그대로다 */
export interface QueryRequestInput {
  /** 질문 원문 (공백만은 안 된다) */
  question: string;
  retrievalMode?: RetrievalMode | null;
  /** 대화 세션 id. 같은 대화의 질문은 같은 id 로 보낸다 */
  sessionId?: string | null;
}

/** QueryRequest 화면 형식 → 서버 형식 요청 본문 */
export function toQueryRequestBody(request: QueryRequestInput): Schemas["QueryRequest"] {
  return {
    question: request.question,
    retrieval_mode: request.retrievalMode,
    session_id: request.sessionId,
  };
}

/** POST /userquery 응답. 오류 상태 코드(status=error)도 이 모양이다 */
export const queryResponseRaw = z.object({
  answer: z.string(),
  citations: z.array(citationRaw).optional(),
  error_code: errorCodeSchema.nullable().optional(),
  meta: queryMetaRaw,
  reason: z.string(),
  request_id: z.string(),
  status: answerStatusSchema,
});

/** POST /userquery 응답. 오류 상태 코드(status=error)도 이 모양이다 */
export interface QueryResponse {
  /** 결론. needs_clarification 이면 되묻는 문장, abstained 면 보류 이유, error 면 서버의 사용자용 문구 */
  answer: string;
  /** answered 면 1개 이상 · 서버가 보내지 않으면 빈 목록 */
  citations: Citation[];
  /** status=error 일 때만, 그리고 반드시 있다. 로그용이며 화면에 보이지 않는다 · 서버가 보내지 않으면 null */
  errorCode: ErrorCode | null;
  meta: QueryMeta;
  /** 근거 */
  reason: string;
  requestId: string;
  status: AnswerStatus;
}

/** QueryResponse 서버 형식 → 화면 형식 */
export function toQueryResponse(raw: z.output<typeof queryResponseRaw>): QueryResponse {
  return {
    answer: raw.answer,
    citations: (raw.citations ?? []).map((item) => toCitation(item)),
    errorCode: raw.error_code ?? null,
    meta: toQueryMeta(raw.meta),
    reason: raw.reason,
    requestId: raw.request_id,
    status: raw.status,
  };
}

/** SessionTurn 서버 형식 검증 */
export const sessionTurnRaw = z.object({
  answer: z.string(),
  asked_at: z.iso.datetime({ offset: true }),
  citations: z.array(citationRaw).optional(),
  question: z.string(),
  request_id: z.string(),
  retrieval_mode: retrievalModeSchema,
  status: answerStatusSchema,
});

/** SessionTurn 화면 형식 */
export interface SessionTurn {
  answer: string;
  /** 질문한 시각 · ms 시각 (서버의 date-time 을 바꾼 값) */
  askedAt: number;
  /** 서버가 보내지 않으면 빈 목록 */
  citations: Citation[];
  question: string;
  requestId: string;
  retrievalMode: RetrievalMode;
  status: AnswerStatus;
}

/** SessionTurn 서버 형식 → 화면 형식 */
export function toSessionTurn(raw: z.output<typeof sessionTurnRaw>): SessionTurn {
  return {
    answer: raw.answer,
    askedAt: Date.parse(raw.asked_at),
    citations: (raw.citations ?? []).map((item) => toCitation(item)),
    question: raw.question,
    requestId: raw.request_id,
    retrievalMode: raw.retrieval_mode,
    status: raw.status,
  };
}

/** SessionInfo 서버 형식 검증 */
export const sessionInfoRaw = z.object({
  created_at: z.iso.datetime({ offset: true }),
  expires_at: z.iso.datetime({ offset: true }).nullable().optional(),
  last_active_at: z.iso.datetime({ offset: true }),
  session_id: z.string(),
  turn_count: z.number().int().min(0),
  turns: z.array(sessionTurnRaw).optional(),
});

/** SessionInfo 화면 형식 */
export interface SessionInfo {
  /** ms 시각 (서버의 date-time 을 바꾼 값) */
  createdAt: number;
  /** 만료 예정 시각 · ms 시각 (서버의 date-time 을 바꾼 값) · 서버가 보내지 않으면 null */
  expiresAt: number | null;
  /** ms 시각 (서버의 date-time 을 바꾼 값) */
  lastActiveAt: number;
  sessionId: string;
  /** 세션 전체 turn 수. turns 는 그중 최근 일부일 수 있다 */
  turnCount: number;
  /** 오래된 것 → 최신 순 · 서버가 보내지 않으면 빈 목록 */
  turns: SessionTurn[];
}

/** SessionInfo 서버 형식 → 화면 형식 */
export function toSessionInfo(raw: z.output<typeof sessionInfoRaw>): SessionInfo {
  return {
    createdAt: Date.parse(raw.created_at),
    expiresAt: raw.expires_at == null ? null : Date.parse(raw.expires_at),
    lastActiveAt: Date.parse(raw.last_active_at),
    sessionId: raw.session_id,
    turnCount: raw.turn_count,
    turns: (raw.turns ?? []).map((item) => toSessionTurn(item)),
  };
}

/** /session/{session_id} 의 limit 최댓값 (계약 maximum) */
export const SESSION_LIMIT_MAXIMUM = 100;

// 생성한 스키마가 openapi-typescript 의 타입(openapi.d.ts)과 같은지 컴파일 때 확인한다 (생성 스크립트의 실수를 잡는다)
type Mutual<A, B> = [A] extends [B] ? ([B] extends [A] ? true : false) : false;
type Same<A, B> = Mutual<A, B> extends true ? Mutual<keyof A, keyof B> : false;
type Expect<T extends true> = T;
/** 생성 결과 확인용 (값으로 쓰지 않는다) */
export type GeneratedMatchesContract = [
  Expect<Same<AnswerStatus, Schemas["AnswerStatus"]>>,
  Expect<Same<ErrorCode, Schemas["ErrorCode"]>>,
  Expect<Same<z.output<typeof apiErrorRaw>, Schemas["ApiError"]>>,
  Expect<Same<z.output<typeof citationRaw>, Schemas["Citation"]>>,
  Expect<Same<z.output<typeof validationErrorRaw>, Schemas["ValidationError"]>>,
  Expect<Same<z.output<typeof httpValidationErrorRaw>, Schemas["HTTPValidationError"]>>,
  Expect<Same<RetrievalMode, Schemas["RetrievalMode"]>>,
  Expect<Same<z.output<typeof healthResponseRaw>, Schemas["HealthResponse"]>>,
  Expect<Same<ModelRole, Schemas["ModelRole"]>>,
  Expect<Same<z.output<typeof queryMetaRaw>, Schemas["QueryMeta"]>>,
  Expect<Same<z.output<typeof queryResponseRaw>, Schemas["QueryResponse"]>>,
  Expect<Same<z.output<typeof sessionTurnRaw>, Schemas["SessionTurn"]>>,
  Expect<Same<z.output<typeof sessionInfoRaw>, Schemas["SessionInfo"]>>,
];
