package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import jakarta.persistence.QueryHint;
import org.jspecify.annotations.NonNull;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.jpa.repository.QueryHints;
import org.springframework.data.repository.query.Param;

import java.util.List;

import static org.hibernate.jpa.HibernateHints.HINT_CACHEABLE;

public interface CommentRepository extends JpaRepository<@NonNull Comment, @NonNull Long> {

	String FIND_BY_ARTICLE_QUERY = """
		SELECT comment
		FROM Comment comment
		WHERE comment.article.id = :articleId
		ORDER BY comment.createdAt ASC
		""";

	@Query(value = FIND_BY_ARTICLE_QUERY)
	@QueryHints(@QueryHint(name = HINT_CACHEABLE, value = "true"))
	List<@NonNull Comment> findByArticleId(@Param("articleId") Long articleId);
}
