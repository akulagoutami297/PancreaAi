-- Run in Supabase SQL Editor or PostgreSQL migration tooling.
ALTER TABLE scans ADD COLUMN IF NOT EXISTS risk_level VARCHAR(50);
ALTER TABLE scans ADD COLUMN IF NOT EXISTS ai_summary TEXT;
ALTER TABLE scans ADD COLUMN IF NOT EXISTS precautions JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE scans ADD COLUMN IF NOT EXISTS recommended_hospitals JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE scans ADD COLUMN IF NOT EXISTS clinical_guidance JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE scans ADD COLUMN IF NOT EXISTS risk_assessment JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE scans ADD COLUMN IF NOT EXISTS explainability JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE scans ADD COLUMN IF NOT EXISTS rag_sources JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE scans ADD COLUMN IF NOT EXISTS confidence_interpretation JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE scans ADD COLUMN IF NOT EXISTS follow_up_guidance JSONB NOT NULL DEFAULT '[]'::jsonb;