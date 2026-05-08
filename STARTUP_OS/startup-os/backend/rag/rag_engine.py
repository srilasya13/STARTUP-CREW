"""
StartupOS — RAG Engine (LlamaIndex + FAISS with keyword fallback)
"""
import time
from typing import Any, Dict, List, Optional
from utils.logger import get_logger
from config import settings

logger = get_logger(__name__)

KNOWLEDGE_BASE = [
    {"id":"kb_001","title":"SaaS Unit Economics","content":"Key SaaS metrics: MRR, ARR, NRR>110% excellent, CAC, LTV, LTV/CAC>3 healthy, CAC Payback<18 months. Rule of 40: Revenue Growth% + EBITDA Margin%>40. Quick Ratio=(New MRR+Expansion MRR)/(Churned+Contraction MRR)>4 is strong.","tags":["saas","metrics","finance"]},
    {"id":"kb_002","title":"Fundraising Strategy","content":"Pre-seed: $500K-$2M prototype stage. Seed: $2M-$5M early traction. Series A: $10M-$20M proven growth $1M+ ARR. YC SAFE standard terms founder-friendly. Build FOMO with parallel investor conversations. Top VCs: a16z Sequoia Benchmark YC Lightspeed.","tags":["fundraising","vc","finance"]},
    {"id":"kb_003","title":"Product-Market Fit","content":"PMF signals: NPS>50, 40%+ very disappointed test, organic referrals, retention curve flattens. Sean Ellis test. Superhuman framework: find very disappointed cohort optimize for them. Retention beats acquisition.","tags":["pmf","product","growth"]},
    {"id":"kb_004","title":"AI/ML Architecture","content":"LLM apps: RAG for grounded responses, fine-tuning for domain expertise, agents for autonomous action. LangChain orchestration, LlamaIndex RAG, LangGraph stateful agents. Vector DBs: Pinecone managed, Chroma local, Weaviate hybrid. Evaluate with RAGAS TruLens.","tags":["ai","ml","architecture"]},
    {"id":"kb_005","title":"Go-To-Market Playbooks","content":"PLG freemium viral self-serve best for dev tools SMB SaaS. SLG enterprise sales high ACV >$50K complex buying. CLG community first developer tools OSS. Content SEO thought leadership inbound takes 6-12 months. ICP: specific company size industry pain point champion role.","tags":["gtm","marketing","sales"]},
    {"id":"kb_006","title":"Legal Essentials","content":"Delaware C-Corp standard VC-backed. File 83b within 30 days. SAFE notes YC standard founder-friendly. IP assignment all founder IP assigned at incorporation. GDPR EU personal data. SOC2 enterprise SaaS. HIPAA health data. Stock option pool 10-15% pre-Series A.","tags":["legal","compliance","ip"]},
    {"id":"kb_007","title":"Fintech Regulation","content":"Money transmission licenses most US states. PCI-DSS card data. SEC registration investment advisors. FINRA broker-dealers. KYC/AML mandatory financial products. BaaS providers: Synapse Unit Column. Stripe Atlas payments. Plaid bank connections.","tags":["fintech","legal","compliance"]},
    {"id":"kb_008","title":"Hiring Benchmarks 2024","content":"Seed engineer $130K-$160K plus 0.5-1% equity. Head of Sales $120K base $80K OTE 0.3-0.7%. Standard vesting 4 years 1-year cliff monthly. Remote work 30-40% salary arbitrage. Culture avoid brilliant jerks optimize learning velocity.","tags":["hr","hiring","compensation"]},
    {"id":"kb_009","title":"Healthtech Landscape","content":"Digital health funding $15B+ annually. FDA clearance 510k for class II devices. HIPAA mandatory. Interoperability: FHIR HL7 standards. EHR integrations Epic Cerner. Telehealth 40x growth post-COVID. AI diagnostics radiology pathology leaders. RPM remote patient monitoring growing 20% CAGR.","tags":["healthtech","healthcare","regulation"]},
    {"id":"kb_010","title":"Enterprise Sales Playbook","content":"Champion vs Economic Buyer vs User vs IT Blocker. MEDDICC framework: Metrics Economic Buyer Decision Criteria Decision Process Identify Pain Champion Competition. Average enterprise deal cycle 6-18 months. Multi-threading: 3+ contacts per account. POC to paid conversion 30-50% with strong CS.","tags":["sales","enterprise","b2b"]},
]


class RAGEngine:
    def __init__(self):
        self._index = None
        self._initialized = False
        self._use_llamaindex = False

    def _initialize(self):
        if self._initialized:
            return
        try:
            from llama_index.core import VectorStoreIndex, Document, Settings as LISettings
            from llama_index.core.node_parser import SentenceSplitter
            documents = [Document(text=d["content"], metadata={"title":d["title"],"tags":",".join(d["tags"])}) for d in KNOWLEDGE_BASE]
            parser = SentenceSplitter(chunk_size=512, chunk_overlap=64)
            nodes = parser.get_nodes_from_documents(documents)
            if settings.OPENAI_API_KEY:
                from llama_index.embeddings.openai import OpenAIEmbedding
                from llama_index.llms.openai import OpenAI as LlamaOpenAI
                LISettings.embed_model = OpenAIEmbedding(model=settings.EMBEDDING_MODEL, api_key=settings.OPENAI_API_KEY)
                LISettings.llm = LlamaOpenAI(model=settings.LLM_MODEL, api_key=settings.OPENAI_API_KEY)
            self._index = VectorStoreIndex(nodes)
            self._use_llamaindex = True
            logger.info("✅ LlamaIndex RAG initialized")
        except Exception as e:
            logger.warning(f"LlamaIndex unavailable ({e}). Using keyword fallback.")
        self._initialized = True

    def ingest_document(self, title, content, tags=None, source="user"):
        import hashlib
        doc_id = hashlib.md5(content.encode()).hexdigest()[:8]
        KNOWLEDGE_BASE.append({"id":f"user_{doc_id}","title":title,"content":content,"tags":tags or []})
        self._initialized = False
        return doc_id

    def query(self, query_text: str, top_k: int = 5, filters=None) -> Dict[str, Any]:
        start = time.time()
        self._initialize()
        if self._use_llamaindex and self._index:
            try:
                qe = self._index.as_query_engine(similarity_top_k=top_k)
                resp = qe.query(query_text)
                sources = []
                if hasattr(resp, "source_nodes"):
                    for n in resp.source_nodes:
                        sources.append({"title":n.metadata.get("title","?"),"score":round(n.score or 0,3),"excerpt":n.text[:200]})
                return {"answer":str(resp),"sources":sources,"confidence":0.88,"processing_time_ms":round((time.time()-start)*1000,1),"engine":"llamaindex"}
            except Exception as e:
                logger.warning(f"LlamaIndex query failed: {e}")
        return self._keyword_fallback(query_text, top_k, start)

    def _keyword_fallback(self, query_text, top_k, start):
        ql = query_text.lower()
        scored = []
        for item in KNOWLEDGE_BASE:
            text = (item["content"]+" "+item["title"]+" "+" ".join(item["tags"])).lower()
            score = sum(text.count(w) for w in ql.split() if len(w)>3)
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]
        if not top:
            return {"answer":"No relevant context found.","sources":[],"confidence":0.3,"processing_time_ms":round((time.time()-start)*1000,1),"engine":"keyword"}
        return {
            "answer":"\n\n".join(f"**{i['title']}**: {i['content'][:300]}" for _,i in top),
            "sources":[{"title":i["title"],"score":round(s/10,3),"excerpt":i["content"][:150]} for s,i in top],
            "confidence":0.72,
            "processing_time_ms":round((time.time()-start)*1000,1),
            "engine":"keyword",
        }
