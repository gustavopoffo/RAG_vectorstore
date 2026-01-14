"""Cliente para integração com Supabase"""
from supabase import create_client, Client
from typing import List, Dict, Any, Optional, Tuple
import logging
import json
import hashlib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SupabaseClient:
    """Cliente para gerenciar dados no Supabase"""
    
    def __init__(self, url: str, key: str):
        """
        Inicializa o cliente Supabase
        
        Args:
            url: URL do projeto Supabase
            key: Chave anônima do Supabase
        """
        self.client: Client = create_client(url, key)
        self.table_name = "rag_chunks"
        self._ensure_table_exists()
    
    def _ensure_table_exists(self):
        """Cria a tabela se não existir"""
        # Nota: A criação de tabelas via SQL deve ser feita manualmente no Supabase
        # ou via migrations. Aqui apenas verificamos se podemos acessar.
        try:
            # Tenta fazer uma query vazia para verificar se a tabela existe
            self.client.table(self.table_name).select("id").limit(1).execute()
            logger.info(f"Tabela {self.table_name} existe")
        except Exception as e:
            logger.warning(f"Tabela {self.table_name} pode não existir. Erro: {str(e)}")
            logger.info("Execute o SQL de criação da tabela no Supabase (veja create_table.sql)")
    
    def _generate_content_hash(self, content: str) -> str:
        """Gera hash SHA256 do conteúdo para detecção de duplicatas"""
        return hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    def _count_chunks_by_source(self, source: str) -> int:
        """Conta chunks existentes para uma fonte específica"""
        try:
            response = self.client.table(self.table_name).select("id", count="exact").eq("source", source).execute()
            return response.count if hasattr(response, 'count') and response.count is not None else 0
        except Exception as e:
            logger.warning(f"Erro ao contar chunks por source: {str(e)}")
            return 0
    
    def _count_chunks_by_source_type(self, source_type: str) -> int:
        """Conta chunks existentes para um tipo de fonte específico"""
        try:
            response = self.client.table(self.table_name).select("id", count="exact").eq("source_type", source_type).execute()
            return response.count if hasattr(response, 'count') and response.count is not None else 0
        except Exception as e:
            logger.warning(f"Erro ao contar chunks por source_type: {str(e)}")
            return 0
    
    def insert_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Insere chunks no Supabase
        
        Args:
            chunks: Lista de chunks com embeddings
            
        Returns:
            Número de chunks inseridos
        """
        if not chunks:
            return 0
        
        inserted = 0
        batch_size = 100  # Supabase tem limite de batch
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            # Prepara dados para inserção
            records = []
            for chunk in batch:
                record = {
                    "content": chunk["content"],
                    "metadata": json.dumps(chunk.get("metadata", {})),
                    "embedding": chunk.get("embedding", []),
                    "source": chunk.get("metadata", {}).get("source", ""),
                    "source_type": chunk.get("metadata", {}).get("source_type", "unknown"),
                    "chunk_index": chunk.get("metadata", {}).get("chunk_index", 0),
                    "total_chunks": chunk.get("metadata", {}).get("total_chunks", 0)
                }
                records.append(record)
            
            try:
                response = self.client.table(self.table_name).insert(records).execute()
                inserted += len(response.data)
                logger.info(f"Inseridos {len(response.data)} chunks (total: {inserted}/{len(chunks)})")
            except Exception as e:
                logger.error(f"Erro ao inserir batch: {str(e)}")
                # Tenta inserir um por um
                for record in records:
                    try:
                        self.client.table(self.table_name).insert(record).execute()
                        inserted += 1
                    except:
                        logger.error(f"Erro ao inserir chunk individual")
        
        return inserted
    
    def search_similar(self, query_embedding: List[float], top_k: int = 5, 
                      source_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Busca chunks similares usando embeddings
        
        Args:
            query_embedding: Embedding da query
            top_k: Número de resultados
            source_type: Filtrar por tipo de fonte (opcional)
            
        Returns:
            Lista de chunks similares
        """
        try:
            # Usa a função de busca por similaridade do Supabase (pgvector)
            # NOTA: A função SQL aceita apenas query_embedding, match_count e filter
            # O threshold está fixo na função SQL (0.7 ou 0.5, dependendo da versão)
            query = self.client.rpc(
                "match_chunks",
                {
                    "query_embedding": query_embedding,
                    "match_count": top_k,
                    "filter": {}
                }
            ).execute()
            
            return query.data if query.data else []
            
        except Exception as e:
            logger.warning(f"Função RPC não disponível, usando busca alternativa: {str(e)}")
            # Fallback: busca simples (menos eficiente)
            return self._simple_search(query_embedding, top_k, source_type)
    
    def _simple_search(self, query_embedding: List[float], top_k: int,
                      source_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Busca simples quando RPC não está disponível"""
        # Busca todos os chunks e calcula similaridade (não recomendado para produção)
        query = self.client.table(self.table_name).select("*")
        
        if source_type:
            query = query.eq("source_type", source_type)
        
        results = query.limit(1000).execute()  # Limite para não sobrecarregar
        
        # Calcula similaridade (cosine similarity)
        chunks_with_scores = []
        for chunk in results.data:
            if chunk.get("embedding"):
                similarity = self._cosine_similarity(
                    query_embedding,
                    chunk["embedding"]
                )
                chunk["similarity"] = similarity
                chunks_with_scores.append(chunk)
        
        # Ordena por similaridade
        chunks_with_scores.sort(key=lambda x: x.get("similarity", 0), reverse=True)
        
        return chunks_with_scores[:top_k]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calcula similaridade de cosseno"""
        import math
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(a * a for a in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def delete_all_chunks(self):
        """Remove todos os chunks (cuidado!)"""
        try:
            self.client.table(self.table_name).delete().neq("id", "0").execute()
            logger.info("Todos os chunks foram removidos")
        except Exception as e:
            logger.error(f"Erro ao remover chunks: {str(e)}")
    
    def delete_chunks_by_source(self, source: str) -> int:
        """
        Remove chunks de uma fonte específica
        
        Args:
            source: Caminho do arquivo ou URL da fonte
        
        Returns:
            Número de chunks removidos
        """
        try:
            # Conta antes de deletar para relatório
            count_before = self._count_chunks_by_source(source)
            
            if count_before == 0:
                return 0
            
            response = self.client.table(self.table_name).delete().eq("source", source).execute()
            deleted_count = len(response.data) if response.data else count_before
            logger.info(f"Removidos {deleted_count} chunks da fonte: {source}")
            return deleted_count
        except Exception as e:
            logger.error(f"Erro ao remover chunks da fonte {source}: {str(e)}")
            return 0
    
    def delete_chunks_by_source_type(self, source_type: str) -> int:
        """
        Remove chunks de um tipo de fonte específico
        
        Args:
            source_type: Tipo da fonte (ex: 'pdf', 'website')
        
        Returns:
            Número de chunks removidos
        """
        try:
            # Conta antes de deletar
            count_before = self._count_chunks_by_source_type(source_type)
            
            if count_before == 0:
                return 0
            
            response = self.client.table(self.table_name).delete().eq("source_type", source_type).execute()
            deleted_count = len(response.data) if response.data else count_before
            logger.info(f"Removidos {deleted_count} chunks do tipo: {source_type}")
            return deleted_count
        except Exception as e:
            logger.error(f"Erro ao remover chunks do tipo {source_type}: {str(e)}")
            return 0
    
    def check_chunk_exists(self, source: str, chunk_index: int) -> bool:
        """
        Verifica se um chunk já existe
        
        Args:
            source: Caminho do arquivo ou URL
            chunk_index: Índice do chunk
            
        Returns:
            True se o chunk já existe
        """
        try:
            response = self.client.table(self.table_name).select("id").eq("source", source).eq("chunk_index", chunk_index).limit(1).execute()
            return len(response.data) > 0 if response.data else False
        except Exception as e:
            logger.warning(f"Erro ao verificar chunk existente: {str(e)}")
            return False
    
    def insert_chunks_with_deduplication(
        self, 
        chunks: List[Dict[str, Any]], 
        replace_existing: bool = False
    ) -> Dict[str, Any]:
        """
        Insere chunks evitando duplicatas com relatório detalhado
        
        Args:
            chunks: Lista de chunks com embeddings
            replace_existing: Se True, remove chunks existentes da mesma fonte antes de inserir
            
        Returns:
            Dicionário com estatísticas da operação:
            {
                'inserted': número de chunks inseridos,
                'removed': número de chunks removidos (se replace_existing),
                'skipped': número de chunks que já existiam (se não replace_existing),
                'is_substitution': True se foi substituição
            }
        """
        if not chunks:
            return {'inserted': 0, 'removed': 0, 'skipped': 0, 'is_substitution': False}
        
        chunks_removed = 0
        is_substitution = False
        
        # Se replace_existing, remove chunks das fontes que serão inseridas
        if replace_existing:
            sources_to_process = set()
            for chunk in chunks:
                source = chunk.get("metadata", {}).get("source", "")
                if source:
                    sources_to_process.add(source)
            
            for source in sources_to_process:
                removed = self.delete_chunks_by_source(source)
                chunks_removed += removed
                if removed > 0:
                    is_substitution = True
        
        # Se replace_existing, insere todos os chunks
        # Senão, insere apenas chunks que não existem
        if replace_existing:
            chunks_to_insert = chunks
            chunks_skipped = 0
        else:
            chunks_to_insert = []
            chunks_skipped = 0
            for chunk in chunks:
                source = chunk.get("metadata", {}).get("source", "")
                chunk_index = chunk.get("metadata", {}).get("chunk_index", 0)
                
                if not self.check_chunk_exists(source, chunk_index):
                    chunks_to_insert.append(chunk)
                else:
                    chunks_skipped += 1
                    logger.debug(f"Chunk já existe (source: {source}, index: {chunk_index}), pulando...")
        
        if not chunks_to_insert:
            logger.info("Nenhum chunk novo para inserir")
            return {
                'inserted': 0,
                'removed': chunks_removed,
                'skipped': chunks_skipped,
                'is_substitution': is_substitution
            }
        
        inserted = self.insert_chunks(chunks_to_insert)
        
        return {
            'inserted': inserted,
            'removed': chunks_removed,
            'skipped': chunks_skipped,
            'is_substitution': is_substitution
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas detalhadas dos chunks"""
        try:
            # Conta total de chunks
            count_response = self.client.table(self.table_name).select("id", count="exact").execute()
            total = count_response.count if hasattr(count_response, 'count') and count_response.count is not None else 0
            
            # Conta por tipo de fonte
            stats_by_type = {}
            try:
                # Busca tipos únicos
                response = self.client.table(self.table_name).select("source_type").execute()
                if response.data:
                    type_counts = {}
                    for row in response.data:
                        source_type = row.get("source_type", "unknown")
                        type_counts[source_type] = type_counts.get(source_type, 0) + 1
                    stats_by_type = type_counts
            except Exception as e:
                logger.debug(f"Erro ao contar por tipo: {str(e)}")
            
            return {
                "total_chunks": total,
                "by_source_type": stats_by_type
            }
        except Exception as e:
            logger.error(f"Erro ao obter estatísticas: {str(e)}")
            return {"total_chunks": 0, "by_source_type": {}}
