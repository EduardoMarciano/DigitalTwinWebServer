package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

@Component
public class AuthorConverter {

	@Transactional
	public AuthorResponse toDTO(Author author) {
		return new AuthorResponse(
				author.getId(),
				author.getName(),
				author.getEmail(),
				author.getCreatedAt(),
				author.getUpdatedAt());
	}

	@Transactional
	public Author toEntity(AuthorRequest request) {
		return new Author(request.id(), request.name(), request.email());
	}
}
