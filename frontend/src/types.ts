export interface DocumentInfo {
  id: string;
  name: string;
  chunks: number;
  seeded: boolean;
}

export interface Health {
  status: "ok";
  llm: string;
  llm_ready: boolean;
  documents: number;
  chunks: number;
  uploads_enabled: boolean;
}

export interface Citation {
  id: number;
  doc_id: string;
  doc_name: string;
  page: number | null;
  section: string | null;
  snippet: string;
  cited: boolean;
  verified: boolean;
  support: number;
  dense_rank: number | null;
  sparse_rank: number | null;
  rerank_score: number;
}

export interface ChatResponse {
  status: "answered" | "not_found";
  answer: string;
  grounded: boolean;
  citations: Citation[];
  warnings: string[];
  standalone_question: string | null;
  latency_ms: number;
}

export interface Turn {
  role: "user" | "assistant";
  content: string;
}

export interface Message {
  id: number;
  role: "user" | "assistant";
  content: string;
  response?: ChatResponse;
  error?: string;
}
