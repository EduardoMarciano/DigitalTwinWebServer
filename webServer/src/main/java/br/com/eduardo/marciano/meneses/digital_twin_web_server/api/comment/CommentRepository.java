package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import jakarta.persistence.QueryHint;
import org.jspecify.annotations.NonNull;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.QueryHints;

import java.util.List;

import static org.hibernate.jpa.HibernateHints.HINT_CACHEABLE;

public interface CommentRepository extends JpaRepository<@NonNull Comment, @NonNull Long> {

	@QueryHints(@QueryHint(name = HINT_CACHEABLE, value = "true"))
	List<Comment> findAllByArticleIdOrderByCreatedAtAsc(Long articleId);
}
