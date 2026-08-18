package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import jakarta.persistence.QueryHint;
import org.jspecify.annotations.NonNull;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.jpa.repository.QueryHints;
import org.springframework.data.repository.query.Param;

import java.util.Set;

import static org.hibernate.jpa.HibernateHints.HINT_CACHEABLE;

public interface ArticleRepository extends JpaRepository<@NonNull Article, @NonNull Long> {

    String QUERY_FILTERS = """
        FROM Article article
        LEFT JOIN article.tags tag
        WHERE (:id IS NULL OR article.id = :id)
        AND (:slug IS NULL OR article.slug = :slug)
        AND (:title IS NULL OR LOWER(article.title) LIKE LOWER(CONCAT('%', CONCAT(:title, '%'))))
        AND (:description IS NULL OR LOWER(article.description) LIKE LOWER(CONCAT('%', CONCAT(:description, '%'))))
        AND (:body IS NULL OR LOWER(CAST(article.body AS string)) LIKE LOWER(CONCAT('%', CONCAT(:body, '%'))))
        AND (:authorId IS NULL OR article.author.id = :authorId)
        AND (:filterByTags = false OR tag.id IN :tagIds)
        """;

    String SEARCH_QUERY =
            "SELECT DISTINCT article " + QUERY_FILTERS;

    String COUNT_QUERY =
            "SELECT COUNT(DISTINCT article.id) " + QUERY_FILTERS;

    @Override
    @QueryHints(@QueryHint(name = HINT_CACHEABLE, value = "true"))
    Page<@NonNull Article> findAll(@NonNull Pageable pageable);

    @Query(value = SEARCH_QUERY, countQuery = COUNT_QUERY)
    @QueryHints(@QueryHint(name = HINT_CACHEABLE, value = "true"))
	Page<@NonNull Article> search(@Param("id") Long id, @Param("slug") String slug, @Param("title") String title, @Param("description") String description, @Param("body") String body, @Param("authorId") Long authorId, @Param("filterByTags") boolean filterByTags, @Param("tagIds") Set<Long> tagIds, Pageable pageable);
}
