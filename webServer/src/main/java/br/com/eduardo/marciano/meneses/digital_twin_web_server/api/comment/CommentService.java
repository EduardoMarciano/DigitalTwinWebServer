package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleService;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorService;
import jakarta.persistence.EntityNotFoundException;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;

@Service
public class CommentService {

	@Autowired
	private CommentRepository commentRepository;

	@Autowired
	private AuthorService authorService;

	@Autowired
	private ArticleService articleService;

	@Autowired
	private CommentConverter commentConverter;

	@Transactional(readOnly = true)
	public List<CommentResponse> findByArticleId(Long articleId) {
		return this.commentRepository.findAllByArticleIdOrderByCreatedAtAsc(articleId).stream()
                .map(this.commentConverter::toDTO).toList();
	}

	@Transactional
	public CommentResponse create(CommentRequest request) {
		return this.commentConverter.toDTO(
                this.commentRepository.save(this.commentConverter.toEntity(request)));
	}

	@Transactional
	public CommentResponse replace(CommentRequest request) {
		Comment comment = this.findComment(request.id());
		if (comment == null) {
			return this.create(request);
		}
		return this.update(comment, request);
	}

	@Transactional
	public CommentResponse update(CommentRequest request) {
		return this.update(this.findComment(request.id()), request);
	}

	private CommentResponse update(Comment comment, CommentRequest request) {
		if (comment == null) {
			return null;
		}
		if (request.body() != null) {
			comment.setBody(request.body());
		}
		if (request.authorId() != null) {
			comment.setAuthor(this.authorService.findEntityById(request.authorId()));
		}
		if (request.articleId() != null) {
			comment.setArticle(this.articleService.findEntityById(request.articleId()));
		}
		return this.commentConverter.toDTO(this.commentRepository.save(comment));
	}

	@Transactional
	public void delete(Long id) {
		Comment comment = this.findComment(id);
		if (comment == null) {
			throw new EntityNotFoundException("Comment not found: " + id);
		}
		this.commentRepository.delete(comment);
	}

	private Comment findComment(Long id) {
		if (id == null) {
			return null;
		}
		return this.commentRepository.findById(id).orElse(null);
	}

}
