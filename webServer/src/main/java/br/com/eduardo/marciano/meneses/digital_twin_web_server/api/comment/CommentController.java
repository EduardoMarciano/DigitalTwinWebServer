package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.util.List;

@RestController
public class CommentController {

	@Autowired
	private CommentService commentService;

	@GetMapping("/comments")
	public ResponseEntity<@NonNull List<CommentResponse>> findByArticleId(@RequestParam Long articleId) {
		return ResponseEntity.ok(this.commentService.findByArticleId(articleId));
	}

	@PostMapping("/comments")
	public ResponseEntity<@NonNull CommentResponse> create(@RequestBody CommentRequest request) {
        if (request.id() != null) {
            throw new IllegalArgumentException("A creation request cannot provide an id");
        }
		return ResponseEntity.ok(this.commentService.create(request));
	}

	@PutMapping("/comments")
	public ResponseEntity<@NonNull CommentResponse> replace(@RequestBody CommentRequest request) {
		requireIdentifier(request);
		return ResponseEntity.ok(this.commentService.replace(request));
	}

	@PatchMapping("/comments")
	public ResponseEntity<@NonNull CommentResponse> update(@RequestBody CommentRequest request) {
		requireIdentifier(request);
		return ResponseEntity.ok(this.commentService.update(request));
	}

	@DeleteMapping("/comments/{id}")
	public ResponseEntity<@NonNull Void> delete(@PathVariable Long id) {
		this.commentService.delete(id);
		return ResponseEntity.noContent().build();
	}

	private static void requireIdentifier(CommentRequest request) {
		if (request.id() == null) {
			throw new IllegalArgumentException("This request must provide the comment id");
		}
	}
}
