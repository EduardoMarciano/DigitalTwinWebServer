package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import org.jspecify.annotations.NonNull;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;

public interface CommentRepository extends JpaRepository<@NonNull Comment, @NonNull Long> {

	List<Comment> findAllByArticleIdOrderByCreatedAtAsc(Long articleId);
}
